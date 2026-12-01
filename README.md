# COMP 480/580 Assignment 2 — MinHash for Efficient Agent Trajectories

Report: [`report/report.pdf`](report/report.pdf). The three required files:

| file | what it does |
|---|---|
| `minhash.py` | Word 3-shingles, 128-function MinHash (universal hashing mod 2^61−1 over blake2b fingerprints; no MinHash library), and a banded LSH index (32 bands × 4 rows). |
| `policy.py` | **Task-level reuse.** LSH retrieval → similarity threshold → the dataset's validation key (from its `INSTRUCTIONS.md`) → answer-consistency check. The threshold is calibrated per dataset from `history.jsonl` alone. Answers are indexed only after `verify.py` passes them. |
| `content.py` | **Content-level reuse.** Tool outputs (`read_file`, `bash`, `grep`) are MinHash-indexed within a trajectory; a near-duplicate of an output already shown in full is replaced by a `[reuse]` reference plus the exact line diff (old and new lines, numbered). Falls back to the original output when the fold is not ≥25% shorter or is too fragmented. Lossless by construction. |

Support scripts (no changes to the harness, datasets or verifiers):

* `run.py` — runs the Spartacus agent (`gemini-3.5-flash-lite`) on each request stream under the four configurations (`baseline`, `task`, `content`, `both`) and grades with each dataset's `verify.py`. Content reuse plugs in through `Harness(extra_tools=...)`, whose tools replace the core tools of the same name. On Windows only, `bash` is routed to Git Bash (with a `python3` shim) instead of `cmd.exe`, identically in every configuration. `--content-reference recent` runs the post-hoc ablation of the report's Section 4.5.
* `simulate.py` — offline replay of the task-level policy (no model calls): threshold sweeps with and without the validation key.
* `simulate_content.py` — offline check of the content layer: every scenario file folded, then rebuilt from the rendered text alone (lossless check), with the savings at each threshold.
* `analyze.py` — tables (`results/summary.md`) and plots (`results/plots/`); `extra_stats.py` — duplicate recall, hard negatives, noise and paired-bootstrap confidence intervals.
* `report/build_report.py` — renders `report/report.md` to PDF (headless Edge/Chrome).

`hidden/` is read only by `verify.py` and by the offline scripts to *score* decisions; `policy.py` and `content.py` never open it.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # Windows: .venv\Scripts\pip install -r requirements.txt
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580
git clone https://github.com/sahiljoshi515/Spartacus
export GEMINI_API_KEY=...                           # read by Spartacus
```

## Exact commands

```bash
DATA=Assignment2_COMP_580/assignment2/datasets

# 1. agent experiments: 8 datasets x 4 configurations (resumable; 1,560 agent runs)
python run.py --data $DATA --spartacus Spartacus \
  --datasets tickets bugs docs hosts configs code revisions logs \
  --configs baseline task content both --workers 8 --out results

# 2. post-hoc ablation (report Section 4.5)
python run.py --data $DATA --spartacus Spartacus --datasets revisions \
  --configs content both --content-reference recent --workers 8 --out results/ablation_recent

# 3. offline analyses (no model calls, deterministic)
python simulate.py         --data $DATA --out results/sim
python simulate_content.py --data $DATA --out results/sim

# 4. tables, plots, statistics
python analyze.py     --data $DATA --results results
python extra_stats.py --data $DATA --results results
```

Seeds: MinHash/LSH hash functions are drawn from `numpy.random.default_rng(580)`; the analysis samples and the bootstrap use `random.Random(580)`. The agent itself samples at Spartacus's fixed temperature (0.4), so agent runs are not bit-reproducible. Every per-task record is under `results/runs/`, and every full agent transcript is in `results/traces.zip`.
