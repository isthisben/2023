# Reproduction notes

Opening either HTML file needs no tools. The following instructions are for an independent rebuild or evaluation audit. The original measurements used an Apple M5 Pro with 48 GiB, macOS 26.5.2, CPython 3.13, Node 24, Chrome 159 and Playwright 1.66.1. Use a separate working directory for a new run. Keep the existing evidence intact. Rebuilt numerical results can vary with platform, GPU and package version.

## Check the scores offline

Extract the evidence ZIP and work from its root. With Python 3.11 or newer, run `python3 scripts/verify_release.py`. Supply the directory containing both HTML files as an optional final argument to check the model hashes too. The verifier recomputes all fourteen scores, gaps, outcomes, counts and speed medians from the included receipts. It checks ordered question IDs, protocol locks and file digests. It needs no package installs, network or GPU. It verifies internal consistency. Independent inference and regrading require the files and public data.

## Repeat inference from a delivered file

Use a **second** extraction of the evidence ZIP, with a working Apple Silicon toolchain, Chrome and the two HTML files in a new `dist` directory. The following Bash commands keep the original score files separate. Run one edition at a time. Set the model to `4B` for the smaller file. The decoder reads only the tokenizer records from the verified HTML. No original checkpoint download is required.

```bash
set -euo pipefail
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm ci --ignore-scripts
bash scripts/compile.sh
.venv/bin/python test/datasets.py
.venv/bin/python -u test/guard.py 3072 600 .venv/bin/python -u test/wasi.py
model=9B
mkdir -p "original-scores/$model"
mv "results/$model/scores" "results/$model/summary.json" "original-scores/$model/"
node test/replay.mjs "$model"
keys=(mmlu-direct hella-balanced arc-direct wino-swap human-standard drop-direct gsm-standard)
.venv/bin/python -u test/preflight.py "$model" "${keys[@]}"
.venv/bin/python test/freeze.py "$model"
queries=()
for key in "${keys[@]}"; do
  n=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["results"][sys.argv[2]]["count"])' "original-scores/$model/summary.json" "${key%%-*}")
  queries+=("$key:$n")
done
.venv/bin/python -u test/guard.py 8192 42000 node test/generation.mjs "$model" official "${queries[@]}"
.venv/bin/python -u test/guard.py 3072 1800 .venv/bin/python -u test/scoreboard.py "$model" --grade
```

For interruptions, rerun only the last two commands with the same shell variables. Inference verifies and resumes each saved stage. The first download of external dependencies and public data needs network access. The browser conducting inference is always offline. The original run order can be recovered from the timestamps and requested endpoints in the individual score receipts. Different Chrome versions, platforms, floating point behavior and timeouts may produce different results.

## Regrade without running the model

The `tokens` directory holds one JSON file per measured task and edition. Each contains generated token IDs, timing, input lengths, check results and, for multiple choice, the offered-letter logits. The decoded text is omitted. Treat reconstructed responses as untrusted. HumanEval grading belongs only in the isolated WASI harness.

Use the installation, compilation, dataset download and WASI control steps above in a separate fresh extraction. Set `model` and `keys` as shown above. Leave the score directory and summary in place until after restoring the traces. With the released HTML in `dist`, run the following commands. The restore step checks each reconstructed JSON line sequence against the digest sealed when that inference stage finished. The grader independently reconstructs the correct labels and verifies each prompt length and generated token sequence.

```bash
node test/replay.mjs "$model"
.venv/bin/python -u test/preflight.py "$model" "${keys[@]}"
.venv/bin/python test/freeze.py "$model"
node test/trace.mjs restore "$model"
mkdir -p "original-scores/$model"
mv "results/$model/scores" "results/$model/summary.json" "original-scores/$model/"
.venv/bin/python -u test/guard.py 3072 1800 .venv/bin/python -u test/scoreboard.py "$model" --grade
```

Compare the new per-item CSV digests with the original summary. HumanEval depends on resource caps, Python version and the pinned WASI runtime. Never pass any generated source to the host interpreter.

## Build from public snapshots

Use a native Apple Silicon environment with the Xcode command-line tools. The package and dataset locks pin the original inputs. The build downloads about 28 GB of public checkpoint data for both editions, verifies file digests, and loads tensor data only. It also needs room for decoded records, packed payloads and the final files. Use at least 60 GB of free storage. Network access is needed for dependencies and public inputs on a fresh machine. The finished files have no network dependency.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm ci --ignore-scripts
bash scripts/compile.sh
.venv/bin/python -u scripts/download.py 4B 9B
.venv/bin/python scripts/corpus.py
.venv/bin/python test/datasets.py
.venv/bin/python test/tokenizer.py 4B
.venv/bin/python test/tokenizer.py 9B
.venv/bin/python -u test/guard.py 8192 1800 bash scripts/make.sh 4B
.venv/bin/python -u test/guard.py 8192 1800 bash scripts/make.sh 9B
node test/capacity.mjs 4B 9B
.venv/bin/python -u test/guard.py 8192 1200 bash test/verify.sh 4B
.venv/bin/python -u test/guard.py 8192 1200 bash test/verify.sh 9B
```

The guard serializes model jobs and monitors Darwin process footprint, memory pressure, swap growth, AC power and a time limit. Place a file named `.cache/PAUSE` to stop cleanly. The inference runner also checks a task-specific pause marker and aborts on a stalled example. Resume with the same command after removing only your own pause marker. Each stage commits a trace digest. Treat a mismatched digest as an error. A new HTML or harness requires a fresh experiment.

## Check the protocol

```sh
.venv/bin/python test/metrics.py
.venv/bin/python test/control.py
node test/resume.mjs
.venv/bin/python test/separation.py
.venv/bin/python test/screen_calibration.py
.venv/bin/python -u test/guard.py 3072 600 .venv/bin/python -u test/wasi.py
```

The control harness uses a fresh Python WASI instance per problem. Never run model-generated code in the host interpreter. The official grader needs the full canonical and negative-control receipt. The resume test uses a six-row synthetic fixture in a temporary directory, completely separate from benchmark data.

## Evaluate a new build

The results folder of the original evidence bundle is read-only evidence for comparison. Work in a fresh copy. Use the same relative structure for the source, dist and results directories. The build writes verified integrity, roundtrip and parity receipts under `.cache/4B` and `.cache/9B`. Copy the three files named `integrity.json`, `roundtrip.json` and `parity.json` for each edition into its own results directory. To reproduce the selected policies directly, use the saved selection and plan JSON with matching artifact hashes. A full re-selection follows the disjoint confirmation procedure in [development.md](development.md).

For each model, use the seven keys formed as `task-style` from its saved plan. A key such as `arc-direct` means the ARC-Challenge task with the direct prompt. Running the following with the appropriate keys reconstructs all official inputs and the same nested samples. The preflight checks every prompt against the tokenizer, including examples not reached by a timed sample.

```sh
.venv/bin/python -u test/preflight.py "$model" "${keys[@]}"
.venv/bin/python -u test/freeze.py "$model" --create
.venv/bin/python -u test/guard.py 8192 42000 node test/generation.mjs "$model" official "${keys[@]}"
.venv/bin/python -u test/guard.py 3072 1800 .venv/bin/python -u test/scoreboard.py "$model" --grade
```

The commands use Bash arrays. The scorer reconstructs reference labels from pinned datasets in its own process. Specify a valid stage count after a key for a bounded comparison, for example `mmlu-direct:1024`. Omitting the count asks for the complete public split. The full command may need resumption. An exact evaluation replay should use the actual saved counts and the approved release hash. The same browser settings apply during replay. Use only a maintained Chrome installation and the reviewed local files. The Android harness targets its own isolated ARM64 API 37 virtual device, with no login, Wi-Fi disabled, airplane mode on and no reverse network mapping. Do not direct it at a personal phone.
