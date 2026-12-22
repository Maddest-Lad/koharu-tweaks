"""Small resumable, anonymous comparisons. No translation calls or model grading."""
import argparse
import csv
import itertools
import json
import os
import secrets
import string
import sys
from collections import defaultdict
from pathlib import Path

from results import check, digest, file_hash, read, save

MEANING = set("mpoat")  # meaning, perspective, omission, addition, terminology
STYLE = set("wrg")  # wording, register, typography
MODES = ("english", "source")


def select(plan, routes, spec):
    """Pin the completed attempts of an entire comparison, including every scene."""
    check(2 <= len(set(routes)) == len(routes) <= 26, "choose 2 to 26 distinct routes")
    root = plan.resolve().with_suffix(".runs")
    jobs = read(root / "state.json")["jobs"]
    check(jobs.keys() == {entry["id"] for entry in read(plan)["jobs"]}, "batch job list changed")
    cases = {}
    for key, job in jobs.items():
        scene, _, route = key.partition(".")
        if route not in routes:
            continue
        check(job["state"] == "done", f"{key} is {job['state']}")
        attempt = root / key / job["attempt"]
        check(read(attempt / "result.json") == job["attempts"][-1], f"{key} result changed")
        cases.setdefault(scene, {})[route] = os.path.relpath(attempt, spec.parent)
    check(cases, "no matching scene.route jobs")
    for scene, found in cases.items():
        check(found.keys() == set(routes), f"{scene} missing {sorted(set(routes) - found.keys())}")
    with spec.open("x", encoding="utf8") as dest:
        json.dump(cases, dest, indent=2, ensure_ascii=False)


def prepare(spec, folder):
    # A route points at a particular verified attempt, not the latest job by name.
    cases, labels = read(spec), None
    pages = []
    rng = secrets.SystemRandom()
    for scene, routes in cases.items():
        labels = labels or set(routes)
        check(set(routes) == labels and 2 <= len(labels) <= 26, "use the same routes on every scene")
        snapshots = {}
        for label, name in routes.items():
            attempt = (spec.parent / name).resolve()
            result = read(attempt / "result.json")
            file = attempt / "snapshot.json"
            check(result["state"] == "done" and file_hash(file) == result["snapshot_sha"]
                  and file_hash(attempt / "result.khr") == result["sha"],
                  f"unverified result {name}")
            snapshots[label] = read(file)
        check(len({s["source"] for s in snapshots.values()}) == 1, "different inputs for " + scene)
        for n, page in enumerate(next(iter(snapshots.values()))["pages"]):
            maps = {}
            for mode in MODES:
                order = list(routes)
                rng.shuffle(order)
                maps[mode] = dict(zip(string.ascii_uppercase, order))
            blocks = []
            for i, b in enumerate(page["blocks"]):
                forms = defaultdict(list)
                for label, snap in snapshots.items():
                    row = snap["pages"][n]["blocks"][i]
                    check(row["id"] == b["id"] and row["source"] == b["source"], "unaligned line")
                    forms[row["translation"] or ""].append(label)
                blocks.append({"ja": b["source"], "id": b["id"], "forms": forms})
            pages.append({"scene": scene, "page": n+1, "maps": maps, "blocks": blocks})
    check(pages, "no pages to grade")
    folder.mkdir()
    save(folder / "key.json", {"spec": digest(cases), "pages": pages})
    print(len(pages), "pages,", len(labels), "routes,",
          sum(len(b["forms"]) for p in pages for b in p["blocks"]), "distinct line readings")


def show(pages, mode, first, last, changes, context):
    for n, page in enumerate(pages, 1):
        if not first <= n <= last:
            continue
        lut = page["maps"].get(mode, {})
        print(f"#{n} {page['scene']} p{page['page']}", "".join(lut))
        rows = list(enumerate(page["blocks"], 1))
        # Both sides of a page turn need this page's permutation.
        if context and n > 1 and pages[n-2]["scene"] == page["scene"]:
            rows[:0] = [("<", b) for b in pages[n-2]["blocks"][-context:]]
        if context and n < len(pages) and pages[n]["scene"] == page["scene"]:
            rows.extend((">", b) for b in pages[n]["blocks"][:context])
        for i, block in rows:
            if changes and isinstance(i, int) and len(block["forms"]) == 1:
                continue
            parts = [] if mode == "english" else [block["ja"]]
            if mode != "japanese":
                forms = []
                for text, labels in block["forms"].items():
                    group = "".join(k for k, v in lut.items() if v in labels)
                    forms.append((group, text or "∅"))
                for group, text in sorted(forms):
                    parts.append((group + " " if len(forms) > 1 else "") + text)
            print(i, " | ".join(parts).replace("\n", "↲"))


def vote(pages, mode, line):
    fields, _, note = line.partition("|")
    n, ranking, *marks = fields.split()
    check(1 <= int(n) <= len(pages), "invalid page")
    page = pages[int(n)-1]
    lut = page["maps"][mode]
    tiers = ranking.replace("=", "").split(">")
    if ranking == "*":
        tiers = ["".join(lut)]
    check(all(tiers) and sorted("".join(tiers)) == sorted(lut), "rank each candidate once")
    flags = {k: defaultdict(set) for k in lut}
    for item in marks:
        block, group, tags = item.split("/")
        idx = int(block)
        check(1 <= idx <= len(page["blocks"]), "invalid block")
        group = "".join(lut) if group == "*" else group
        check(group and set(group) <= lut.keys() and tags and set(tags) <=
              (STYLE if mode == "english" else MEANING | STYLE), "bad label or flag")
        for k in group:
            flags[k][idx].update(tags)
    if "context" not in note.lower():
        for i, b in enumerate(page["blocks"], 1):
            for names in b["forms"].values():
                check(len({frozenset(flags[k].get(i, ())) for k, v in lut.items() if v in names}) == 1,
                      f"p{n} line {i}: inconsistent flags for identical wording")
        for a, b in itertools.combinations(lut, 2):
            if all(any(lut[a] in names and lut[b] in names for names in x["forms"].values())
                   for x in page["blocks"]):
                check(any(a in tier and b in tier for tier in tiers), f"p{n}: identical pages must tie")
    return str(int(n)), {
        "note": note.strip(), "ranks": {lut[k]: i for i, tier in enumerate(tiers) for k in tier},
        "marks": {lut[k]: {str(i): "".join(sorted(v)) for i, v in m.items()} for k, m in flags.items()}}


def report(pages, scores, mode, folder, baseline):
    labels = sorted(scores["1"]["ranks"])
    check(baseline is None or baseline in labels, "unknown baseline")
    totals = defaultdict(lambda: [0, 0, 0])
    pairs = defaultdict(lambda: [0]*5)
    with (folder / (mode + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        output = csv.writer(f)
        output.writerow(["scene", "page", "label", "rank", "meaning", "style", "flags", "note"])
        for i, page in enumerate(pages, 1):
            score = scores[str(i)]
            rank = score["ranks"]
            errors = {}
            for k in labels:
                marks = score["marks"][k]
                meaning = {n for n, tags in marks.items() if set(tags) & MEANING}
                style = {n for n, tags in marks.items() if set(tags) & STYLE}
                errors[k] = style if mode == "english" else meaning
                counts = [int(rank[k] == 0), len(meaning), len(style)]
                totals[k] = [x+y for x, y in zip(totals[k], counts)]
                output.writerow([page["scene"], page["page"], k, rank[k], *counts[1:], marks, score["note"]])
            for a, b in itertools.permutations(labels, 2):
                result = pairs[a, b]
                result[0 if rank[a] < rank[b] else 1 if rank[a] > rank[b] else 2] += 1
                result[3] += len(errors[b] - errors[a])
                result[4] += len(errors[a] - errors[b])
    with (folder / (mode + "-pairs.csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate", "baseline", "wins", "losses", "ties", "cleared", "introduced"])
        for (a, b), counts in pairs.items():
            writer.writerow([a, b, *counts])
    print(mode, len(scores), "pages | top incl ties / meaning flags / style flags")
    if baseline is not None:
        print(f"vs {baseline} | wins / losses / ties / cleared / introduced")
    for label in labels:
        paired = pairs[label, baseline] if baseline is not None and label != baseline else []
        print(label, *totals[label], *paired)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sheet", type=Path)
    cli.add_argument("action", choices=("prepare", "show", "vote", "status", "report"))
    cli.add_argument("mode", choices=(*MODES, "japanese"), nargs="?", default="source")
    cli.add_argument("first", type=int, nargs="?", default=1)
    cli.add_argument("last", type=int, nargs="?")
    cli.add_argument("--baseline", help="show the paired report against this route")
    cli.add_argument("--batch", type=Path, help="prepare a new sheet from this completed batch")
    cli.add_argument("--routes", nargs="+", help="route suffixes of scene.route jobs to include")
    cli.add_argument("--changes", action="store_true")
    cli.add_argument("--context", type=int, default=0, help="adjoining lines on each side of a page turn")
    args = cli.parse_args()
    folder = args.sheet.with_suffix(".blind")
    if args.batch or args.routes:
        if args.action != "prepare" or not args.batch or not args.routes:
            cli.error("use prepare with both --batch and --routes")
        select(args.batch, args.routes, args.sheet)
    if args.action == "prepare":
        prepare(args.sheet, folder)
        return
    book = read(folder / "key.json")
    check(book["spec"] == digest(read(args.sheet)), "comparison changed")
    pages, mode = book["pages"], args.mode
    if args.action == "show":
        check(args.context >= 0, "negative context")
        show(pages, mode, args.first, args.last or args.first+2, args.changes, args.context)
        return
    check(mode in MODES, "use english or source")
    ballots = {}
    for reading in MODES:
        path = folder / (reading + ".json")
        scores = ballots[reading] = read(path) if path.exists() else {}
        pending = next((n for n in range(1, len(pages)+1) if str(n) not in scores), None)
        if args.action == "status":
            print(reading, len(scores), "/", len(pages), f"next #{pending}" if pending else "complete")
        elif args.action == "report":
            check(not pending, f"still blinded: {reading} page {pending} pending")
    if args.action == "status":
        return
    scores = ballots[mode]
    if args.action == "vote":
        for line in sys.stdin:
            if line.strip():
                n, item = vote(pages, mode, line)
                check(n not in scores or scores[n] == item, f"already judged p{n}")
                scores[n] = item
        save(folder / (mode + ".json"), scores)
        print(mode, len(scores), "/", len(pages))
    else:
        report(pages, scores, mode, folder, args.baseline)


if __name__ == "__main__":
    main()
