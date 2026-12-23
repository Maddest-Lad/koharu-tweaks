"""Run one isolated example process. All paths and logs are local to the attempt."""
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from results import check, file_hash, reduce_attempt, save, usage


class Unavailable(Exception):
    """This worker cannot use the selected model. Do not switch it silently."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def origin(address):
    url = urlsplit(address)
    check(url.scheme in {"http", "https"} and url.hostname and url.username is None
          and not url.query and not url.fragment and url.path in ("", "/")
          and not any(c.isspace() or c in "\\?#" for c in address) and url.port != 0,
          "expected a plain origin, without credentials, path or query")
    return url.scheme, url.hostname, url.port or (443 if url.scheme == "https" else 80)


def api(address, path, body=None, timeout=12):
    origin(address)
    req = Request(address.removesuffix("/") + path, data=None if body is None else json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=timeout) as resp:
        return json.load(resp)


def target(model, deadline):
    """Allow loading an explicitly selected model on an idle host. Never evict."""
    address, key, length = model["url"], model["key"], model["context"]
    for attempt in range(2):
        inventory = api(address, "/api/v1/models", timeout=max(.1, min(12, deadline-time.time())))["models"]
        matches = [m for m in inventory if m["key"] == key]
        if len(matches) != 1:
            raise Unavailable(f"model {key} missing or ambiguous")
        entry = matches[0]
        if "bytes" in model and entry["size_bytes"] != model["bytes"]:
            raise Unavailable("selected model size changed")
        instances = entry["loaded_instances"]
        if not instances and not attempt and model.get("load_if_idle"):
            if any(m["loaded_instances"] for m in inventory):
                raise Unavailable("another model is loaded")
            if deadline - time.time() < 90:
                raise Unavailable("insufficient time to load model")
            result = api(address, "/api/v1/models/load", {"model": key, "context_length": length},
                         timeout=min(300, deadline-time.time()))
            if result.get("status") != "loaded":
                raise Unavailable("load not confirmed")
            continue
        if model.get("instance"):
            instances = [i for i in instances if i["id"] == model["instance"]]
        if len(instances) != 1 or instances[0]["config"].get("context_length") != length:
            raise Unavailable(f"{key} requires one matching instance at {length} tokens")
        caps = entry["capabilities"]
        cfg = instances[0]["config"]
        return dict(model=key, instance=instances[0]["id"], bytes=entry["size_bytes"],
                    quantization=entry.get("quantization"), capabilities=caps,
                    config={k: cfg[k] for k in ("context_length", "eval_batch_size", "parallel",
                            "flash_attention", "offload_kv_cache_to_gpu") if k in cfg})
    raise Unavailable("could not verify model")


def command(job, folder, parent, model_id, endpoint, seconds):
    cmd = [job["binary"], "--out", str(folder / "result.khr")]
    if endpoint:
        cmd += ["--endpoint", endpoint["url"], "--context", str(endpoint["context"])]
    action = job["action"]
    cmd.append(action)
    if action == "read":
        if "recognizer" in job:
            cmd += ["--recognizer", job["recognizer"]]
        cmd.extend(["--from", str(parent / "result.khr")] if parent else job["images"])
    else:
        cmd.append(str(parent / "result.khr") if parent else job["file"])
    if action in ("translate", "review"):
        cmd.append(model_id)
        if action == "translate":
            if job.get("text_only"):
                cmd.append("--text-only")
            if job.get("prompt"):
                cmd += ["--instructions", str(folder / "prompt.txt")]
        else:
            cmd += [str(folder / "prompt.txt"), "--seconds", str(max(1, int(seconds)-8))]
            if job.get("fluency"):
                cmd.append("--fluency")
        if job.get("reasoning"):
            cmd += ["--reasoning", job["reasoning"]]
    return cmd


def run(job, folder, parent, deadline, stop):
    start = time.time()
    result = {"state": "failed", "started": start, "attempt": folder.name}
    end = min(deadline, start + job["limit"])
    try:
        if job.get("prompt"):
            (folder / "prompt.txt").write_text(job["prompt"], encoding="utf8")
        if job["action"] == "read" and not parent:
            for file, sha in zip(job["images"], job["hashes"], strict=True):
                check(file_hash(Path(file)) == sha, "source image changed")
        elif job["action"] == "measure":
            check(file_hash(Path(job["file"])) == job["file_sha"], "input project changed")
        if parent and file_hash(parent / "result.khr") != job["parent_sha"]:
            raise ValueError("draft changed after verification")
        model = job.get("target", {})
        endpoint = model if "url" in model else None
        model_id = model.get("key")
        if endpoint:
            observed = target(model, end)
            save(folder / "model.json", observed)
            caps = observed["capabilities"]
            if job["action"] == "review" and not caps.get("trained_for_tool_use"):
                raise Unavailable("no tool support")
            if not job.get("text_only") and not caps.get("vision"):
                raise Unavailable("no vision support")
            if job.get("reasoning") and job["reasoning"] not in caps.get("reasoning", {}).get("allowed_options", []):
                raise Unavailable("unsupported reasoning setting")
            model_id = "lmstudio/" + observed["instance"]
        result["setup"] = round(time.time()-start, 2)
        args = command(job, folder, parent, model_id, endpoint, end-time.time())
        env = dict(os.environ, RUST_LOG="warn,koharu_agent::agent=debug,koharu_pipeline::stages::translate::turn=debug")
        env.pop("TEST_BUDGET", None)
        env["NO_PROXY"] = env["no_proxy"] = "*"
        if stop.is_set() or end <= time.time():
            result.update(state="interrupted", reason="stopped before process start")
            return result
        check(file_hash(Path(job["binary"])) == job["binary_sha"], "benchmark binary changed")
        with (folder / "events.jsonl").open("xb") as out, (folder / "worker.log").open("xb") as log:
            with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=log,
                                  env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
                save(folder / "pid.json", {"pid": proc.pid, "started": time.time()})
                while proc.poll() is None:
                    left = end-time.time()
                    if left <= 0 or stop.wait(min(.25, left)):
                        proc.kill()
                        result.update(state="interrupted" if stop.is_set() else "timeout",
                                      reason="stopped" if stop.is_set() else "elapsed limit")
                        return result
                result["exit"] = proc.returncode
        result["process"] = round(time.time()-start-result["setup"], 2)
        try:
            metrics, issues = reduce_attempt(folder, job, parent)
            result["metrics"] = metrics
        except Exception:
            if not proc.returncode:
                raise
            issues = []
        if proc.returncode:
            with (folder / "worker.log").open("rb") as log:
                log.seek(max(0, log.seek(0, 2)-2400))
                details = log.read().decode("utf8", errors="replace")
            lines = [s for s in details.splitlines() if s.startswith("Error:")]
            result["reason"] = (issues or lines or [f"exit {proc.returncode}"])[0][:220]
            # LM Studio can wrap the engine's shutdown (503) in HTTP 400.
            shutdown = endpoint is not None and any(
                "Engine protocol predict stream returned an error" in line
                and "server is shutting down" in line and "unavailable_error" in line
                for line in details.splitlines()
            )
            if "evaluation model or context changed" in details:
                result["state"] = "blocked"
            elif shutdown or any(t in details.lower() for t in ("connection reset", "connection refused",
                     "error sending request", "timed out", "502 bad gateway", "503 service unavailable")):
                result["state"] = "transient"
        else:
            result["sha"] = file_hash(folder / "result.khr")
            result["snapshot_sha"] = file_hash(folder / "snapshot.json")
            if issues:
                result.update(state="incomplete", reason=" / ".join(issues)[:220])
            else:
                result["state"] = "done"
    except Unavailable as exc:
        result.update(state="blocked", reason=str(exc))
    except HTTPError as exc:
        result.update(state="transient" if exc.code in (429, 502, 503, 504) else "blocked", reason=str(exc))
    except (URLError, ConnectionError, TimeoutError) as exc:
        result.update(state="transient", reason=str(exc))
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__} {exc}"[:220]
    finally:
        if "metrics" not in result and (folder / "worker.log").is_file():
            result["metrics"] = usage(folder / "worker.log")
        result["wall"] = round(time.time()-start, 2)
        save(folder / "result.json", result)
    return result
