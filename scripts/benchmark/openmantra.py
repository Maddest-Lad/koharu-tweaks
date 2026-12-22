"""Fetch a fixed private, noncommercial validation sample. See README.md."""
import argparse
import json
import statistics
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

REVISION = "59341ad922284a8be219b7784feb5a79779a1447"
ROOT = f"https://raw.githubusercontent.com/mantra-inc/open-mantra-dataset/{REVISION}"


def fetch(folder, name):
    path = folder / name
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        req = Request(f"{ROOT}/{name}", headers={"User-Agent": "Koharu-local-benchmark/1"})
        with urlopen(req, timeout=45) as response:
            body = response.read()
        if name.endswith(".jpg") and not body.startswith(b"\xff\xd8\xff"):
            raise ValueError("Expected JPEG for " + name)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(body)
        tmp.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    root = parser.parse_args().destination
    for name in ("LICENSE.md", "README.md"):
        fetch(root, name)
    books = json.loads(fetch(root, "annotation.json").read_bytes())
    samples = {}
    for book in books:
        # Select typical density from each book using only Japanese annotations.
        pages = book["pages"]
        spans = [pages[i:i+6] for i in range(len(pages)-5)]
        counts = [sum(bool(t["text_ja"].strip()) for p in span for t in p["text"])
                  for span in spans]
        median = statistics.median(counts)
        k = min(range(len(spans)), key=lambda i: (abs(counts[i]-median), i))
        title = book["book_title"]
        paths = [p["image_paths"]["ja"] for p in spans[k]]
        for path in paths:
            name = PurePosixPath(path)
            if (name.parts[:-1] != ("images", title, "ja") or name.suffix != ".jpg"
                    or not name.stem.isdigit() or "\\" in path or ".." in name.parts):
                raise ValueError("Unexpected sample path")
            fetch(root, path)
        samples[title] = paths
        print(title, k+1, "to", k+6, counts[k], "annotations")
    (root / "selection.json").write_text(json.dumps({"revision": REVISION, "books": samples},
                                                   indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
