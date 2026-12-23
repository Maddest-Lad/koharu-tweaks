"""Regression tests for batch ownership, artifact integrity, and blind scoring."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run
import worker
from judge import main as judge, select, vote
from results import digest, file_hash, read, reduce_attempt, save


class BatchTests(unittest.TestCase):
    def test_silent_page_failure_and_new_lettering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("input", "review"):
                (root / name).mkdir()
            original, edited = root / "input", root / "review"
            records = [{"project_id": "sample"}, {"saved_page": {"id": 1}},
                       {"page": 1, "id": 1, "blocks": [
                           {"id": "a", "source": "...", "translation": None},
                           {"id": "b", "source": "はい", "translation": None}]},
                       {"step": {"kind": "failed", "page": 1, "reason": "blank line"}},
                       {"step": {"kind": "ended", "outcome": {"kind": "done"}}}]
            with patch("results.usage", return_value={}), patch("results.events", return_value=records):
                _, issues = reduce_attempt(original, {"action": "translate"}, None)
                self.assertIn("p1 blank line", issues)
                self.assertIn("1 Japanese lines without translations", issues)
                records[3:] = [{"step": {"kind": "ended", "outcome": {
                    "kind": "failed", "reason": "could not load recognizer"}}}]
                _, issues = reduce_attempt(original, {"action": "translate"}, None)
                self.assertIn("could not load recognizer", issues)
                records[2]["blocks"][0]["translation"] = "..."
                with self.assertRaisesRegex(ValueError, "translation layer"):
                    reduce_attempt(edited, {"action": "review"}, original)

    def test_check_print_across_a_page_turn_without_changing_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records = [{"project_id": "sample"}]
            lines = [("約束は", "A promise is"), ("守るものだ", "is meant to be kept!{")]
            for i, (source, translation) in enumerate(lines, 1):
                records.extend([{"saved_page": {"id": i}},
                                {"page": i, "id": i, "blocks": [
                                    {"id": i, "source": source, "translation": translation}]}])
            records.append({"step": {"kind": "ended", "outcome": {"kind": "done"}}})
            with patch("results.usage", return_value={}), patch("results.events", return_value=records):
                stats, issues = reduce_attempt(root, {"action": "translate"}, None)
            self.assertFalse(issues)
            with patch("results.usage", return_value={"reasoning": 12}), patch("results.events", return_value=records):
                _, mismatch = reduce_attempt(root, {"action": "translate", "reasoning": "off"}, None)
            self.assertTrue(any("reasoning" in issue for issue in mismatch))
            self.assertEqual(stats["alerts"], 1)
            alert, = read(root / "alerts.json")
            self.assertEqual((alert["page"], alert["block"], len(alert["flags"])), (2, 1, 2))
            self.assertEqual(read(root / "snapshot.json")["pages"][1]["blocks"][0]["translation"], lines[1][1])

    def test_reread_only_changes_recognized_words(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original, reread = root / "original", root / "reread"
            original.mkdir()
            reread.mkdir()

            def records(path):
                source = "原" if path == original else "別"
                return [{"project_id": "p"}, {"saved_page": {
                    "id": 1, "background": {"file": "scan"}, "layers": [
                        {"id": "x", "source": {"content": source, "frame": "box"}}]}},
                    {"page": 1, "id": 1, "blocks": [
                        {"id": "x", "source": source, "translation": None}]},
                    {"step": {"kind": "ended", "outcome": {"kind": "done"}}}]

            with patch("results.usage", return_value={}), patch("results.events", side_effect=records):
                reduce_attempt(original, {"action": "read", "images": ["image.jpg"]}, None)
                metrics, problems = reduce_attempt(reread, {"action": "read"}, original)
                self.assertEqual((metrics["changed"], problems), (1, []))
                moved = records(reread)
                moved[1]["saved_page"]["layers"][0]["source"]["frame"] = "moved"
                with patch("results.events", side_effect=lambda p: moved if p == reread else records(p)):
                    with self.assertRaisesRegex(ValueError, "frames"):
                        reduce_attempt(reread, {"action": "read"}, original)

    def test_resume_checks_worker_identity_after_pid_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            specs = {"a": {"action": "measure", "lane": "pc"}}
            state = run.recover(root, specs, 1)
            state["jobs"]["a"].update(state="running", attempt="try-01", began=90)
            save(root / "state.json", state)
            folder = root / "a" / "try-01"
            folder.mkdir(parents=True)
            save(folder / "pid.json", {"pid": 77, "started": 100})
            processes = unittest.mock.Mock()
            with patch.dict("sys.modules", psutil=processes):
                worker = processes.Process.return_value
                worker.create_time.return_value = 99.9
                with self.assertRaisesRegex(ValueError, "still alive"):
                    run.recover(root, specs, 1)
                worker.create_time.return_value = 200
                resumed = run.recover(root, specs, 1)
                self.assertEqual(resumed["deadline"], state["deadline"])
                self.assertEqual(resumed["jobs"]["a"]["state"], "pending")
                self.assertEqual(resumed["jobs"]["a"]["attempts"][0]["state"], "interrupted")

    def test_stop_resume_and_failed_parent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.khr"
            source.write_bytes(b"original")
            plan = root / "plan.json"
            save(plan, dict(hours=1, default="dev", binaries={"dev": "source.khr"},
                            models={"model": {"key": "koharu/test", "lane": "pc"},
                                    "second": {"key": "koharu/other", "lane": "pc"}},
                            jobs=[dict(id="base", action="measure", file="source.khr"),
                                  dict(id="a", action="translate", model="model", parent="base"),
                                  dict(id="b", action="translate", model="model", parent="a"),
                                  dict(id="c", action="translate", model="second", parent="base"),
                                  dict(id="d", action="measure", lane="server", file="source.khr")]))
            seen = []

            def attempt(job, where, parent, deadline, stop):
                key = where.parent.name
                seen.append(key)
                result = dict(state="done", wall=.1, attempt=where.name)
                if key == "a" and where.name == "try-01":
                    stop.set()
                    result.update(state="interrupted")
                elif key == "a":
                    result.update(state="failed")
                else:
                    file = where / "result.khr"
                    snap = where / "snapshot.json"
                    file.write_bytes(b"verified")
                    save(snap, {})
                    result.update(sha=file_hash(file), snapshot_sha=file_hash(snap))
                save(where / "result.json", result)
                return result

            with patch.object(run, "run", attempt), patch.object(run.signal, "signal"), patch.object(run, "summary"):
                run.execute(plan, root, "pc")
                first = read(root / "state.json")
                self.assertEqual(seen, ["base", "a"])
                self.assertEqual(run.execute(plan, root, "server"), 0)
                partial = read(root / "state.json")["jobs"]
                self.assertEqual(partial["d"]["state"], "done")
                self.assertEqual(partial["a"]["state"], "pending")
                self.assertEqual(run.execute(plan, root, models=["second"]), 0)
                self.assertEqual(read(root / "state.json")["jobs"]["a"]["attempts"], first["jobs"]["a"]["attempts"])
                run.execute(plan, root)
                last = read(root / "state.json")
                self.assertEqual(first["deadline"], last["deadline"])
                self.assertEqual(seen, ["base", "a", "d", "c", "a"])
                self.assertEqual(last["jobs"]["b"]["state"], "skipped")
                self.assertEqual(len(last["jobs"]["a"]["attempts"]), 2)
                (root / "base/try-01/result.khr").write_bytes(b"unexpected change")
                with self.assertRaisesRegex(ValueError, "verified result changed"):
                    run.execute(plan, root)
                self.assertEqual(source.read_bytes(), b"original")

    def test_validate_targets_before_recording_attempts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scene.khr").write_bytes(b"source")
            plan = root / "plan.json"
            spec = dict(hours=1, default="dev", binaries={"dev": "scene.khr"},
                        models={"a": dict(key="one", lane="first", context=2048, url="http://local"),
                                "b": dict(key="two", lane="other", context=2048, url="http://LOCAL:80/")},
                        jobs=[dict(id="base", action="measure", file="scene.khr"),
                              dict(id="a", action="translate", model="a", parent="base"),
                              dict(id="b", action="translate", model="b", parent="base")])
            save(plan, spec)
            with self.assertRaisesRegex(ValueError, "two lanes"):
                run.prepare(plan)
            spec["models"]["b"]["url"] = "http://user:secret@local"
            save(plan, spec)
            with self.assertRaisesRegex(ValueError, "credentials"):
                run.execute(plan, root)
            self.assertFalse((root / "state.json").exists())

    def test_wrapped_shutdown_retries_once_without_retrying_bad_requests(self):
        import sys
        import threading
        import time

        error = r'Error: status 400 Bad Request: {"error":"Engine protocol predict stream returned an error: '
        shutdown = error + r'{\"code\":503,\"message\":\"server is shutting down\",\"type\":\"unavailable_error\"}"}'
        job = dict(action="translate", target={"url": "http://example.invalid"}, limit=30,
                   binary=sys.executable, binary_sha=file_hash(Path(sys.executable)))
        model = {"capabilities": {"vision": True}, "instance": "test"}
        record = {"attempts": []}
        for message, expected in [(shutdown, "pending"), (shutdown, "blocked"),
                                  (error + 'invalid input"}', "failed")]:
            cmd = [sys.executable, "-c", "import sys; sys.exit(sys.argv[1])", message]
            with tempfile.TemporaryDirectory() as tmp, patch.object(worker, "target", return_value=model), \
                    patch.object(worker, "command", return_value=cmd):
                result = worker.run(job, Path(tmp), None, time.time()+30, threading.Event())
                run.finish(record, result)
                self.assertEqual(record["state"], expected)

    def test_model_mismatch_never_evicts_or_loads(self):
        import time
        model = dict(key="target", url="http://localhost:1234", context=200192, load_if_idle=True)
        for names in [("other",), ("target",)]:
            entries = [{"key": name, "loaded_instances": [{"id": name, "config": {"context_length": 1024}}]
                        if name in names else []} for name in ("target", "other")]
            with patch.object(worker, "api", return_value={"models": entries}) as api:
                with self.assertRaises(worker.Unavailable):
                    worker.target(model, time.time()+200)
                self.assertEqual(api.call_count, 1)

    def test_same_scenes_and_completed_attempts_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan, spec = root / "trial.json", root / "pair.json"
            batch = root / "trial.runs"
            jobs = {}
            for key in ("one.a", "one.a.b", "two.a"):
                attempt = batch / key / "try-02"
                attempt.mkdir(parents=True)
                result = {"state": "done", "attempt": attempt.name}
                save(attempt / "result.json", result)
                jobs[key] = dict(result, attempts=[result])
            save(batch / "state.json", {"jobs": jobs})
            save(plan, {"jobs": [{"id": k} for k in jobs]})
            with self.assertRaisesRegex(ValueError, "two missing"):
                select(plan, ["a", "a.b"], spec)
            self.assertFalse(spec.exists())
            del jobs["two.a"]
            save(batch / "state.json", {"jobs": jobs})
            save(plan, {"jobs": [{"id": "one.a"}, {"id": "one.a.b"}]})
            select(plan, ["a", "a.b"], spec)
            self.assertEqual(root / read(spec)["one"]["a.b"], batch / "one.a.b" / "try-02")

    def test_same_translation_same_grade(self):
        pages = [{"maps": {"source": {"A": "x", "B": "y", "C": "z"}},
                  "blocks": [{"forms": {"Mary": ["x", "y"], "May": ["z"]}}]}]
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            vote(pages, "source", "1 AB>C 1/A/m")
        with self.assertRaisesRegex(ValueError, "identical pages"):
            vote(pages, "source", "1 A>B>C")
        _, scores = vote(pages, "source", "1 AB>C 1/C/t")
        self.assertEqual(scores["marks"]["z"], {"1": "t"})

    def test_one_completed_pass_cannot_reveal_the_other(self):
        with tempfile.TemporaryDirectory() as temp:
            sheet = Path(temp) / "sample.json"
            folder = sheet.with_suffix(".blind")
            folder.mkdir()
            save(sheet, {"scene": {"raw": "a", "review": "b"}})
            save(folder / "key.json", {"spec": digest(read(sheet)), "pages": [{}, {}]})
            save(folder / "english.json", {"1": {}, "2": {}})
            save(folder / "source.json", {"2": {}})
            with patch("sys.argv", ["judge.py", str(sheet), "report", "english"]):
                with self.assertRaisesRegex(ValueError, "source page 1 pending"):
                    judge()
            self.assertFalse((folder / "english.csv").exists())


if __name__ == "__main__":
    unittest.main()
