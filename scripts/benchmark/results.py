"""Reduce one Koharu evaluation to counts and a verified, ordered text snapshot."""
import hashlib
import json
import re
from collections import Counter

# Spaces, interpuncts and long vowel marks alone are often preserved lettering.
JAPANESE = re.compile(r"[ぁ-ゖァ-ヺｦ-ﾝ㐀-鿿々]")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def check(condition, why):
    if not condition:
        raise ValueError(why)


def rows(pages):
    return [b for page in pages for b in page["blocks"]]


def usage(path):
    # This is the benchmark child's stderr, never the inference server's logs.
    calls = []
    with path.open(encoding="utf8", errors="replace") as stream:
        for line in stream:
            if not re.search(r"(?:agent|translation) completion usage=Usage \{", line):
                continue
            calls.append({name: int(n) for name, n in
                          re.findall(r"\b(\w+_tokens): Some\((\d+)\)", line)})
    stats = {"calls": len(calls)}
    for name in ("input", "output", "reasoning", "cached_input"):
        values = [x.get(name + "_tokens") for x in calls]
        stats[name] = sum(values) if values and None not in values else None
    stats["max_reply"] = max((x["output_tokens"] for x in calls if "output_tokens" in x), default=None)
    stats["context"] = max((x["input_tokens"] + x["output_tokens"] for x in calls
                            if "input_tokens" in x and "output_tokens" in x), default=None)
    return stats


def events(folder):
    with (folder / "events.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            if line.startswith("{"):
                yield json.loads(line)


def shape(value, ocr=False):
    # Each pass may change just its own text. A reread updates OCR provenance too.
    if isinstance(value, dict):
        if isinstance(value.get("source"), dict):
            if ocr:
                value["source"].pop("content", None)
                value["source"].pop("language", None)
                value.get("attributes", {}).get("c2pa", {}).pop("ocr", None)
            elif isinstance(value.get("translation"), dict):
                del value["translation"]["content"]
        for child in value.values():
            shape(child, ocr)
    elif isinstance(value, list):
        for child in value:
            shape(child, ocr)


def reduce_attempt(folder, job, parent):
    action = job["action"]
    calls, finished, failures = {}, set(), Counter()
    steps, stored, pages, reports = [], [], [], []
    metrics = usage(folder / "worker.log")
    image_refs = []
    meta = None
    first_edit = None
    noops = applied = retries = 0
    tools = Counter()
    for data in events(folder):
        if "ms" in data:
            metrics["seconds"] = round(data["ms"] / 1000, 3)
        if "project_id" in data:
            meta = data
        elif "saved_page" in data:
            page = data["saved_page"]
            image_refs.append(page.get("background"))
            shape(page)
            stored.append(page)
        elif "blocks" in data:
            pages.append(data)
        elif "step" in data:
            step = data["step"]
            steps.append(step)
            if step["kind"] == "finished":
                metrics.setdefault("first_page", metrics["seconds"])
        elif "progress" in data:
            reports.append(data)
        elif "event" in data:
            event = data["event"]
            kind = event.get("type")
            if kind == "continuing":
                retries += 1
            elif kind == "tool_started":
                tools[event["tool"]] += 1
                calls[event["call"]] = event
            elif kind == "tool_finished":
                finished.add(event["call"])
                if event.get("error"):
                    failures[event["tool"]] += 1
                elif event["tool"] == "edit":
                    changes = len((event.get("result") or {}).get("changed", []))
                    applied += changes
                    args = calls[event["call"]].get("arguments") or {}
                    noops += max(0, len(args.get("edits", args.get("ops", []))) - changes)
                    if changes and first_edit is None:
                        first_edit = metrics["seconds"]
    check(meta and pages and [p["id"] for p in stored] == [p["id"] for p in pages],
          "missing or mismatched saved pages")
    check([p["page"] for p in pages] == list(range(1, len(pages)+1)), "page sequence changed")
    blocks = rows(pages)
    source = [[p["id"], [(b["id"], b["source"]) for b in p["blocks"]]] for p in pages]
    snapshot = {"source": digest([meta, image_refs, source]), "structure": digest([meta, stored]),
                "pages": pages}
    if parent is not None:
        previous = read(parent / "snapshot.json")
        if action == "read":
            frames = [event["saved_page"] for event in events(parent) if "saved_page" in event]
            shape(frames)
            check(digest([meta, frames]) == previous["structure"], "project or reference frames changed")
            shape(frames, ocr=True)
            shape(stored, ocr=True)
            before = rows(previous["pages"])
            check(frames == stored and all(a["id"] == b["id"] and a["translation"] == b["translation"]
                  for a, b in zip(before, blocks, strict=True)), "recognition changed frames or lettering")
            metrics["changed"] = sum(a["source"] != b["source"] for a, b in zip(before, blocks))
        else:
            check(previous["source"] == snapshot["source"], "page, block, metadata, scan or OCR changed")
        if action == "review":
            before = rows(previous["pages"])
            for i, (original, edited) in enumerate(zip(before, blocks, strict=True), 1):
                check((original["translation"] is None) == (edited["translation"] is None),
                      f"translation layer added or removed at block {i}")
            check(previous["structure"] == snapshot["structure"], "unexpected non-text edit")
            changes = [(a.get("translation") or "", b.get("translation") or "")
                       for a, b in zip(before, blocks, strict=True)
                       if a.get("translation") != b.get("translation")]
            metrics["changed"] = len(changes)
            metrics["cosmetic"] = sum(re.sub(r"\W", "", a.casefold()) ==
                                      re.sub(r"\W", "", b.casefold()) for a, b in changes)
    target = {b["id"] for b in blocks if JAPANESE.search(b["source"])}
    missing = sum(b["id"] in target and not (b.get("translation") or "").strip() for b in blocks)
    # A valid JSON reply can still have shifted text into the wrong bubble.
    # These are review leads, not proof that an individual line is wrong.
    alerts = []
    continuation = None
    if action in {"review", "translate"}:
        for page in pages:
            for i, b in enumerate(page["blocks"], 1):
                text = b["translation"] or ""
                if b["id"] not in target:
                    continue
                flags = []
                if not text.strip():
                    flags.append("blank")
                if re.search(r"(?:https?://|\b[\w-]+\.(?:com|net|org|se)\b)", text, re.I):
                    flags.append("web address")
                if JAPANESE.search(text):
                    flags.append("Japanese retained")
                if re.search(r"\*[^*\n]+\*", text):
                    flags.append("asterisks")
                if text.count("{") != text.count("}") and not re.search(r"[{}]", b["source"]):
                    flags.append("unmatched brace")
                if continuation and text.casefold().startswith(continuation[1] + " "):
                    flags.append("repeated word across bubbles")
                continuation = re.search(r"\b(a|an|the|is|are|was|were|will|must|can)$", text.casefold())
                if flags:
                    alerts.append({"page": page["page"], "block": i, "flags": flags})
        save(folder / "alerts.json", alerts)
    metrics.update(pages=len(pages), blocks=len(blocks), japanese=len(target),
                   missing=missing if action in {"review", "translate"} else None,
                   overflow=sum(bool((b.get("fit") or {}).get("overflow")) for b in blocks),
                   tools=dict(tools), tool_errors=dict(failures), retries=retries, alerts=len(alerts),
                   first_edit=first_edit, applied=applied, noops=noops)
    save(folder / "snapshot.json", snapshot)
    issues = []
    if action in {"translate", "read"}:
        numbers = {page["id"]: page["page"] for page in pages}
        for step in steps:
            if step["kind"] == "failed":
                issues.append(f"p{numbers.get(step.get('page'), '?')} {step.get('reason', 'stage failed')}")
        if not (steps and steps[-1].get("outcome", {}).get("kind") == "done"
                and steps[-1]["kind"] == "ended"):
            outcome = steps[-1].get("outcome", {}) if steps else {}
            issues.append(outcome.get("reason") or "pipeline did not complete cleanly")
        if action == "read" and not parent and (len(pages) != len(job["images"]) or not all(image_refs)):
            issues.append("incomplete image import")
    elif action == "review":
        report = reports[-1] if reports else {}
        progress = report.get("progress") or {}
        editorial = progress.get("editorial") or {}
        covered = {n for a, b in progress.get("reviewed", []) for n in range(a, b+1)}
        decisions = editorial.get("decisions", [])
        metrics.update(covered=len(covered), stage=editorial.get("stage"),
                       decisions=len(decisions),
                       unresolved=sum(d.get("resolution") in (None, "ambiguous", "needs_review")
                                      for d in decisions))
        if len(reports) != 1 or report.get("error") or not (report.get("reply") or "").strip():
            issues.append(report.get("error") or "no final reply")
        if set(calls) != finished:
            issues.append("unmatched tool calls")
        if (covered != set(range(1, len(pages)+1)) or progress.get("remaining")
                or progress.get("changed") or progress.get("deferred")):
            issues.append("incomplete review")
        if job.get("fluency") and editorial.get("stage") != "final":
            issues.append("missing final stage")
    if action in {"review", "translate"} and missing:
        issues.append(f"{missing} Japanese lines without translations")
    if job.get("reasoning") == "off" and metrics.get("reasoning"):
        issues.append("provider reported reasoning despite requested off mode")
    return metrics, issues
