"""Run and inspect a bounded local Koharu benchmark. See README.md for the plan format."""
import argparse
import csv
import os
import re
import signal
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from statistics import median

from results import check, digest, events, file_hash, read, save, usage
from worker import origin, run

VALID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")


def prepare(path):
    config = read(path)
    jobs, hashes, lanes = {}, {}, {}
    root = path.parent.resolve()
    names = {"state.json", "state.json.part", "metrics.csv", "metrics.csv.part", "stop"}
    check(config.keys() <= {"hours", "limit", "default", "binaries", "models", "jobs"},
          "unknown plan option")

    def pin(key):
        file = (root / key).resolve(strict=True)
        check(file.is_file(), f"missing file {key}")
        if file not in hashes:
            hashes[file] = file_hash(file)
        return str(file), hashes[file]

    for entry in config["jobs"]:
        spec = entry.copy()
        key = spec.pop("id")
        check(VALID.fullmatch(key) and not key.endswith(".") and key.casefold() not in names,
              f"invalid or duplicate job {key}")
        names.add(key.casefold())
        action = spec["action"]
        allowed = {
            "measure": {"file", "lane"},
            "read": {"images", "parent", "lane", "recognizer"},
            "translate": {"parent", "model", "prompt", "reasoning", "text_only"},
            "review": {"parent", "model", "prompt", "reasoning", "fluency"},
        }
        check(action in allowed and spec.keys() <= allowed[action] | {"action", "binary", "limit"},
              f"{key}: unknown action or option")
        check(all(isinstance(spec.get(k, False), bool) for k in ("text_only", "fluency")),
              f"{key}: expected a boolean")
        spec["limit"] = spec.get("limit", config.get("limit", 900))
        check(type(spec["limit"]) in (int, float) and 1 <= spec["limit"] <= 28800, "invalid time limit")
        if "reasoning" in spec:
            check(isinstance(spec["reasoning"], str) and spec["reasoning"].strip(),
                  f"{key}: specify a reasoning level or omit it for the provider default")
        bin_key = spec.get("binary", config["default"])
        spec["binary"], spec["binary_sha"] = pin(config["binaries"][bin_key])
        spec["build"] = bin_key
        if action == "read":
            check(("parent" in spec) != ("images" in spec), "read takes either images or a parent")
        if "parent" in spec:
            upstream = spec["parent"]
            check(upstream in jobs, f"{key}: parent must precede child")
            spec["parent_id"] = digest(jobs[upstream])
        if action in {"translate", "review"}:
            check("parent" in spec, "translation and review require a parent")
            target = config["models"][spec["model"]]
            spec["target"], spec["lane"] = target, target["lane"]
            if target["key"].startswith("koharu/"):
                check(target.keys() == {"key", "lane"}, "invalid local model options")
            else:
                check(target.keys() <= {"key", "lane", "url", "context", "bytes", "instance", "load_if_idle"}
                      and isinstance(target.get("load_if_idle", False), bool), "invalid server options")
                check(target["url"] and type(target["context"]) is int and target["context"] > 0,
                      "missing endpoint or context")
                # Validate before writing the target to a persistent attempt file.
                lane = lanes.setdefault(origin(target["url"]), spec["lane"])
                check(lane == spec["lane"], "one server cannot occupy two lanes")
            if "prompt" in spec:
                spec["prompt"] = (root / spec["prompt"]).read_text(encoding="utf8")
            if action == "review":
                check(spec.get("prompt", "").strip(), "missing review instruction")
        else:
            spec["lane"] = spec.get("lane", "pc")
            if action == "measure":
                spec["file"], spec["file_sha"] = pin(spec["file"])
            else:
                if "recognizer" in spec:
                    check(VALID.fullmatch(spec["recognizer"]), "invalid recognizer ID")
                if "images" in spec:
                    check(spec["images"], "empty OCR job")
                    paths = [pin(x) for x in spec["images"]]
                    spec["images"], spec["hashes"] = map(list, zip(*paths))
        check(VALID.fullmatch(spec["lane"]), "invalid worker name")
        jobs[key] = spec
    check(jobs and type(config["hours"]) in (int, float) and 0 < config["hours"] <= 8,
          "expected jobs and a budget of at most eight hours")
    return jobs, config["hours"]


@contextmanager
def exclusive(path):
    # The OS releases this directory lock even on an abrupt exit.
    with path.open("a+b") as file:
        file.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def attempt_path(root, key, record):
    return root / key / record["attempt"]


def recover(root, specs, hours):
    path = root / "state.json"
    now = time.time()
    state = read(path) if path.exists() else {"start": now, "deadline": now + hours*3600, "jobs": {}}
    jobs = state["jobs"]
    check(jobs.keys() <= specs.keys(), "cannot remove jobs from a started batch")
    for key, spec in specs.items():
        record = jobs.setdefault(key, {"state": "pending", "attempts": [], "fingerprint": digest(spec),
                                      "action": spec["action"], "lane": spec["lane"],
                                      "model": spec.get("model"), "parent": spec.get("parent")})
        check(record["fingerprint"] == digest(spec), f"{key} changed, use a new job ID or plan")
        if record["state"] == "running":
            d = attempt_path(root, key, record)
            if (d / "result.json").is_file():
                finish(record, read(d / "result.json"))
            else:
                if (d / "pid.json").is_file():
                    # A detached child can outlive the runner, and a reboot can
                    # reassign its PID. The worker saved this time after spawn.
                    import psutil
                    saved = read(d / "pid.json")
                    try:
                        created = psutil.Process(saved["pid"]).create_time()
                    except psutil.NoSuchProcess:
                        pass
                    else:
                        check(created > saved["started"] + 1,
                              f"{key} worker {saved['pid']} is still alive")
                finish(record, {"state": "interrupted", "attempt": d.name,
                                "wall": round(now-record["began"], 2), "reason": "worker lost"})
        if record["state"] in {"done", "incomplete"}:
            d = attempt_path(root, key, record)
            last = record["attempts"][-1]
            check(file_hash(d / "result.khr") == last["sha"] and
                  file_hash(d / "snapshot.json") == last["snapshot_sha"], f"{key}: verified result changed")
        elif record["state"] in {"blocked", "interrupted"}:
            record["state"] = "pending"
    return state


def finish(record, outcome):
    record["attempts"].append(outcome)
    status = outcome["state"]
    if status == "transient":
        status = "pending" if sum(x["state"] == "transient" for x in record["attempts"]) < 2 else "blocked"
    record["state"] = status


def report(root, state):
    save(root / "state.json", state)
    temp = root / "metrics.csv.part"
    columns = ("job lane action model parent status tries total_s seconds setup first_page first_edit "
               "pages covered blocks japanese missing changed cosmetic applied noops overflow decisions "
               "unresolved calls input output max_reply reasoning context views tool_errors retries alerts reason").split()
    with temp.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for key, rec in state["jobs"].items():
            attempts = rec["attempts"]
            last = attempts[-1] if attempts else {}
            m = last.get("metrics", {})
            row = dict(rec, **m)
            row.update(job=key, status=rec["state"], tries=len(attempts),
                       total_s=round(sum(a["wall"] for a in attempts), 2), setup=last.get("setup"),
                       views=m.get("tools", {}).get("view"), tool_errors=sum(m.get("tool_errors", {}).values()),
                       reason=rec.get("reason") or last.get("reason"))
            writer.writerow(row)
    try:
        temp.replace(root / "metrics.csv")
    except PermissionError:
        # A spreadsheet may temporarily hold the derived CSV open on Windows.
        pass


def summary(root, state, n=4):
    jobs = state["jobs"]
    current = time.time()
    counts = Counter(x["state"] for x in jobs.values())
    spent = sum(a["wall"] for x in jobs.values() for a in x["attempts"])
    print(f"{len(jobs)} jobs | " + " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
          + f" | {spent/60:.1f} worker min | {max(0, state['deadline']-current)/60:.0f} min left")
    for key, rec in jobs.items():
        if rec["state"] == "running":
            folder = attempt_path(root, key, rec)
            counts = Counter()
            try:
                for item in events(folder):
                    step, event = item.get("step", {}), item.get("event", {})
                    if step.get("kind") in ("finished", "failed"):
                        counts[step["kind"]] += 1
                    if event.get("type") == "tool_finished":
                        counts["errors" if event.get("error") else event["tool"]] += 1
                tokens = usage(folder / "worker.log")
                counts["calls"] = tokens["calls"]
                if tokens["reasoning"]:
                    counts["thinking"] = tokens["reasoning"]
            except (OSError, ValueError):
                # A worker can be starting or writing the last event. Only
                # the final reduction requires a complete file.
                pass
            print(f"  {rec['lane']}  {key}  {current-rec['began']:.0f}s",
                  *(f"{k}={v}" for k, v in counts.items()))
    seen = set()
    for key, rec in jobs.items():
        if rec["state"] not in ("failed", "blocked", "incomplete", "timeout") or len(seen) >= n:
            continue
        why = rec.get("reason") or (rec["attempts"] or [{}])[-1].get("reason", "")
        if why not in seen:
            print(f"  {rec['state']} {key}  {why[:125]}")
            seen.add(why)


def compare(state):
    """Group scene.route IDs only for display. Dependencies are always explicit."""
    routes = defaultdict(list)
    elapsed = {}
    for name, record in state["jobs"].items():
        if record["action"] in ("translate", "review"):
            # Parents precede children. Count a shared draft once for each
            # alternative workflow. A measured input is already translated or OCR'd.
            elapsed[name] = elapsed.get(record["parent"], 0) + sum(a["wall"] for a in record["attempts"])
            routes[name.partition(".")[2] or name].append(record)
    print("route  done  wall_s  workflow_s  first_s  edits  noops  views  errors  doubts  retries  input  output  thinking  peak  max_reply")
    for route, jobs in routes.items():
        attempts = [a for j in jobs for a in j["attempts"]]
        if not attempts:
            continue
        done = sum(j["state"] == "done" for j in jobs)
        workflow = sum(elapsed.get(j["parent"], 0) for j in jobs)
        wall = sum(a["wall"] for a in attempts)
        metrics = [a.get("metrics", {}) for a in attempts]

        def tokens(name, stat=sum):
            values = [m.get(name) for m in metrics]
            return stat(values) if None not in values else "?"

        first = [m["first_edit"] for m in metrics if m.get("first_edit") is not None]
        print(route, f"{done}/{len(jobs)}", round(wall, 1),
              round(wall + workflow, 1) if done == len(jobs) else "-",
              round(median(first), 1) if first else "-",
              sum(j["attempts"][-1]["metrics"].get("changed", 0) for j in jobs if j["state"] == "done"),
              sum(m.get("noops", 0) for m in metrics),
              sum(m.get("tools", {}).get("view", 0) for m in metrics),
              sum(sum(m.get("tool_errors", {}).values()) for m in metrics),
              sum(m.get("unresolved", 0) for m in metrics),
              sum(m.get("retries", 0) for m in metrics),
              tokens("input"), tokens("output"), tokens("reasoning"), tokens("context", max),
              tokens("max_reply", max))


def execute(plan, root, lane_only=None, models=None):
    specs, hours = prepare(plan)
    eligible = {k: s for k, s in specs.items() if not lane_only or s["lane"] == lane_only}
    check(eligible, f"no such lane: {lane_only}")
    if models:
        check(set(models) <= {s.get("model") for s in eligible.values()}, "unknown model for these lanes")
        # Prepare the source jobs once. A later pass can use a different model
        # on the same machine without trying to evict the one currently loaded.
        eligible = {k: s for k, s in eligible.items() if "model" not in s or s["model"] in models}
    lanes = {s["lane"] for s in eligible.values()}
    state = recover(root, specs, hours)
    jobs, deadline = state["jobs"], state["deadline"]
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    busy, blocked = {}, set()
    report(root, state)
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        while True:
            if (root / "STOP").exists():
                stop.set()
            if not stop.is_set():
                for key, spec in eligible.items():
                    rec = jobs[key]
                    if rec["state"] != "pending":
                        continue
                    lane = spec["lane"]
                    parent = spec.get("parent")
                    previous = jobs[parent] if parent else None
                    if previous and previous["state"] in {"failed", "timeout", "incomplete", "skipped"}:
                        rec.update(state="skipped", reason=f"requires {parent}")
                        continue
                    if time.time() >= deadline:
                        rec.update(state="expired", reason="batch deadline")
                        continue
                    if spec.get("model") in blocked or previous and previous["state"] == "blocked":
                        rec.update(state="blocked", reason="model or prerequisite unavailable")
                        continue
                    if lane in busy or previous and previous["state"] != "done":
                        continue
                    run_spec = spec.copy()
                    source = None
                    if previous:
                        source = attempt_path(root, parent, previous)
                        run_spec["parent_sha"] = previous["attempts"][-1]["sha"]
                    attempt = f"try-{len(rec['attempts'])+1:02d}"
                    where = root / key / attempt
                    # Reserve the attempt durably before its first file. A crash
                    # during setup must not cause the next run to reuse it.
                    rec.update(state="running", attempt=attempt, began=time.time())
                    rec.pop("reason", None)
                    report(root, state)
                    where.mkdir(parents=True)
                    save(where / "job.json", run_spec)
                    busy[lane] = (key, pool.submit(run, run_spec, where, source, deadline, stop))
            if not busy:
                break
            completed, _ = wait([item[1] for item in busy.values()], timeout=1,
                                return_when=FIRST_COMPLETED)
            for lane, (key, task) in list(busy.items()):
                if task not in completed:
                    continue
                outcome = task.result()
                finish(jobs[key], outcome)
                if jobs[key]["state"] == "blocked":
                    blocked.add(specs[key]["model"])
                del busy[lane]
                report(root, state)
    report(root, state)
    summary(root, state)
    return 0 if all(jobs[k]["state"] == "done" for k in eligible) else 2


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "status", "stop", "check", "compare"))
    cli.add_argument("plan", type=Path)
    cli.add_argument("--lane", help="run only this lane, leaving the rest available to resume")
    cli.add_argument("--models", nargs="+", help="run source jobs and these models from the plan")
    args = cli.parse_args()
    if (args.lane or args.models) and args.action != "run":
        cli.error("--lane and --models apply to run")
    root = args.plan.resolve().with_suffix(".runs")
    if args.action == "status":
        summary(root, read(root / "state.json"))
    elif args.action == "compare":
        compare(read(root / "state.json"))
    elif args.action == "stop":
        (root / "STOP").touch()
    elif args.action == "check":
        specs, hours = prepare(args.plan)
        print(len(specs), "jobs", dict(Counter(s["lane"] for s in specs.values())), hours, "hours")
    else:
        root.mkdir(exist_ok=True)
        with exclusive(root.parent / ".benchmark.lock"):
            (root / "STOP").unlink(missing_ok=True)
            return execute(args.plan, root, args.lane, args.models)


if __name__ == "__main__":
    sys.exit(main())
