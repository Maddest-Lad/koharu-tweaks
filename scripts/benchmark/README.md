# Koharu translation benchmark

Run the real translation pipeline and built-in Agent against isolated copies of closed projects. The desktop can stay closed. Each job writes a fresh project, a verified text snapshot, measurements, and private diagnostic files. The runner never reads LM Studio logs.

## Start a batch

Build once from the repository root with `cargo gc build -p koharu-agent --example evaluate`. Use Python 3.11 or newer. Put inputs, copied binaries, prompts, plans, and results under a private folder such as `tmp/bench`. Keep the binary unchanged until the batch ends.

A small plan in `tmp/bench/trial.json` could look like this. Paths are relative to the plan. Replace the two model keys and context lengths with the instances you intend to test.

```json
{
  "hours": 8,
  "default": "dev",
  "binaries": {"dev": "evaluate.exe"},
  "models": {
    "a": {"lane": "pc", "url": "http://127.0.0.1:1234", "key": "model-a", "context": 32768},
    "b": {"lane": "server", "url": "http://host.local:1234", "key": "model-b", "context": 65536}
  },
  "jobs": [
    {"id": "scene", "action": "measure", "file": "recognized.khr"},
    {"id": "scene.a", "action": "translate", "model": "a", "parent": "scene", "prompt": "draft.txt"},
    {"id": "scene.b", "action": "translate", "model": "b", "parent": "scene", "prompt": "draft.txt"},
    {"id": "scene.a.b", "action": "review", "model": "b", "parent": "scene.a", "prompt": "review.txt", "fluency": true, "reasoning": "off", "limit": 1200}
  ]
}
```

```sh
python scripts/benchmark/run.py check tmp/bench/trial.json
python scripts/benchmark/run.py run tmp/bench/trial.json
python scripts/benchmark/run.py status tmp/bench/trial.json
python scripts/benchmark/run.py compare tmp/bench/trial.json
```

Use one lane per GPU and one plan directory for workers sharing those GPUs. Jobs need unique IDs. List parents before children. A lane takes the first ready job in plan order. Use `scene.route` IDs for the comparison table and automatic grading sheets. Dependencies come from `parent`.

- To run detection and recognition, use `"action": "read"` with `"images": ["01.jpg", "02.jpg"]` in place of the measure job. Include the pages in reading order. Set `recognizer` to a Koharu recognizer ID to test a specific OCR model. Omit it for the pipeline default. The first run may download weights. To compare another recognizer without repeating detection, use a second read job with `"parent": "scene"` in place of `images`. It runs recognition in the same frames on another copy.
- A built-in model uses a key such as `koharu/index-translate-35b-a3b-preview` and a lane. Omit the server fields. Keep other large models off that GPU. For text alone set `"text_only": true` on a translation.
- LM Studio workers use the specified server anonymously. No desktop credentials or settings are copied. Supply `instance` when more than one copy of a model is loaded. Optional `bytes` pins the reported model size. The default requires a loaded model. Set `load_if_idle` to true only if the worker may load that exact model on an empty server. The runner never unloads models.
- Omit `reasoning` for the provider default. A run requesting `off` is incomplete if the provider reports reasoning tokens. A missing count remains unknown. For a fluency review, `off` opts that model out of thinking for the review. Omit `fluency` to test the ordinary Agent. Ask it to mark completed ranges explicitly. Use trusted test data and isolated instances. A general Agent can invoke more tools.
- Each job's `limit` is in seconds and includes load and setup. The default is 900. Batch hours include downtime. Use `stop` with the plan path for a resumable interruption, then `run` with the same plan. Reusing the plan never resets its deadline. Append new IDs for more jobs, or use a new plan filename for a fresh batch. Changing a previously recorded job, input, binary, or prompt stops the resume.
- Completed jobs survive interruptions. A canceled job restarts from its verified input in a new attempt directory. After a hard crash with an outstanding process, recovery uses the Python package `psutil` to check if the old process is still alive. Resolve any mismatch or live process first.
- When one machine is unavailable, use `run tmp/bench/trial.json --lane server` to run just the server jobs with finished prerequisites. Other lanes keep their progress. The original batch deadline still applies.
- When two models share one GPU, use `run tmp/bench/trial.json --models a`, switch the loaded model, then use `--models b` with the same plan. This includes read and measure jobs on the chosen lanes. List multiple model labels together to keep other machines busy. A job waiting on another model stays pending until its parent has finished and you run the dependent model again.
- A transient transport failure gets one retry. A server mismatch blocks jobs for that model. A failed or incomplete draft skips dependent work. Independent jobs continue. A nonzero exit warrants a status check. The full details are in `trial.runs/state.json` and each individual attempt.

## Interpret results

Start with `status` and `compare`. During a run, status shows completed pipeline steps or tool calls, plus usage reported so far. A model still working on its first answer may show zero calls. Read `metrics.csv` for individual jobs. Counts include unsuccessful attempts where available. Wall time includes setup and retries. For complete routes `workflow_s` adds the upstream translation and review times, excluding recognition and any costs incurred before a measured snapshot. `retries` counts automatic output-limit continuations. `peak` is the largest reported input plus output on a single call. `max_reply` is the largest output, including any thinking counted by the provider. Edits count net differences on successfully completed reviews. The first edit time is the median across attempts that made an edit. Doubts count unresolved decisions at the end of each attempt. Input tokens include replayed history. A question mark means counters were unavailable. Measure each candidate against the same saved draft and count first-pass time once when comparing complete workflows.

The Rust worker checks each reopened page and background file. The runner verifies page and block order, original text, and that reviews only touch translation spans. Missing Japanese translations, failed steps and incomplete review coverage prevent a clean pass. The checks in `alerts.json` flag possible issues such as a web address inside dialogue, a stray brace, or a repeated word at a bubble or page boundary. Fit flags come from the renderer. These are leads for review. A clean run can still change the meaning, omit a clue or shift dialogue to a different bubble.

## Judge without seeing model labels

For a batch using `scene.route` IDs, create a sheet and randomize its labels in one command. This pins each completed attempt and checks that the requested routes cover the same scenes. A missing or unsuccessful job stops the comparison.

```sh
python scripts/benchmark/judge.py tmp/bench/pair.json prepare --batch tmp/bench/trial.json --routes a b a.b
```

For a comparison across batches, write the sheet yourself. Use the same labels on every scene and point each at a specific completed attempt. For example, save the following in `tmp/bench/pair.json` and run `python scripts/benchmark/judge.py tmp/bench/pair.json prepare`.

```json
{
  "scene": {
    "draft": "trial.runs/scene.a/try-01",
    "edited": "trial.runs/scene.a.b/try-01"
  }
}
```

```sh
python scripts/benchmark/judge.py tmp/bench/pair.json show japanese 1 3
python scripts/benchmark/judge.py tmp/bench/pair.json show english 1 3
python scripts/benchmark/judge.py tmp/bench/pair.json vote english
python scripts/benchmark/judge.py tmp/bench/pair.json status
python scripts/benchmark/judge.py tmp/bench/pair.json show source 1 3
python scripts/benchmark/judge.py tmp/bench/pair.json vote source
python scripts/benchmark/judge.py tmp/bench/pair.json report source
```

Record hard details from the original pages first. English and source views use different random labels per page. For a sentence across two pages, add `--context 2` to show the adjoining lines under the same labels. Arrows mark those lines. Score only numbered blocks. Use `--changes` for a quick look at changed lines. A review limited to differences cannot count shared errors.

`status` shows the first ungraded page for each reading without revealing the labels. Both readings must be complete before either report opens. Use `--baseline` with a route name on `report` to include the paired counts in the summary. The pairwise reports count lines on which one version has an issue and the other is clear. The English report compares style flags. The source report compares meaning flags. Check the individual passages before interpreting these as actual fixes.

Feed votes on standard input, one per line. For example, `1 A>B 3/B/p | B reversed the offer of help.` ranks A first on page 1 and flags a perspective error in B on block 3. Blocks restart on each page. Use `AB>C` for a tie above C or `*` to tie the whole page. Use `4/*/o` for an omission all versions share. Flag identical wording consistently unless the note explains a difference in context. The allowed codes are m for meaning, p for perspective, o for omission, a for addition, t for terminology, w for wording, r for register and g for typography. Only w, r and g apply in English mode. Votes persist after every submission. Finish both readings before revealing results. The report writes page details and pairwise wins, losses, ties, fixes and regressions under `pair.blind`.

## Optional public sample

For private noncommercial testing, `python scripts/benchmark/openmantra.py tmp/bench/openmantra` selects one consecutive six-page sequence with typical dialogue density from each of five titles. It saves the source and credit information. Keep the English translations out of prompts and consult them only after grading. Public examples may have appeared in training.

Credit [OpenMantra](https://github.com/mantra-inc/open-mantra-dataset) and Hinami et al., [Towards Fully Automated Manga Translation](https://arxiv.org/abs/2012.14271), AAAI 2021. The [dataset license](https://github.com/mantra-inc/open-mantra-dataset/blob/main/LICENSE.md) is CC BY-NC 4.0. The repository contains no sample pages or translations.

Run the focused checks with `python scripts/benchmark/test_run.py`.
