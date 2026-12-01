# COMP 480/580 Assignment 2 — MinHash for Efficient Agent Trajectories

**Runhua Liu (rl218)** · code: [github.com/XcutingUnicorn235/comp580-a2-minhash](https://github.com/XcutingUnicorn235/comp580-a2-minhash) · model `gemini-3.5-flash-lite` · harness Spartacus (unmodified)

**Datasets evaluated (8):** `tickets`, `bugs`, `docs` (record-based) and `hosts`, `configs`, `code`, `revisions`, `logs` (corpus-based). `citations` and `threads` were left out of the agent runs; the offline analyses cover all ten.

## 1 Summary

* **Task-level reuse is where the savings are.** Over 390 tasks it cuts input tokens by **33.5 %** (paired-bootstrap 95 % CI −43 % … −23 %), and model requests, tool calls and wall-clock time by about 29 % each. Accuracy is unchanged (94.9 % vs. 94.6 %).
* **It never reused a wrong answer.** It reused 129 of the 156 true duplicates and **none of the 77 hard negatives**. The validation key does the safety work: with MinHash similarity alone, every threshold we tried (0.05–0.95) gives wrong answers on some dataset. At a fixed threshold of 0.8, for example, the offline replay gives 41 wrong reuses and finds fewer duplicates (Section 4.6).
* **Content-level reuse is lossless but small.** An offline replay rebuilds all 577 folded files exactly from the rendered text, with savings of 22–54 % when files are read whole. Inside agent runs, though, the savings attributable to it are 4.3 % of baseline tokens, which is below the run-to-run noise. Reading the failed traces shows two ways a lossless diff can still mislead the model (Section 5, Q4). A post-hoc change of reference choice removes one of them and doubles the saving on revisions; its effect on accuracy is within noise.
* **Overhead is negligible.** All MinHash and diff work in the combined configuration takes 18 s, against 3,041 s of wall-clock time saved.

## 2 Implementation

### 2.1 MinHash and LSH (`minhash.py`)

* **Shingles.** Lower-cased alphanumeric tokens, three consecutive tokens per shingle. Task-level text keeps numbers (`E-1042` is not `E-1043`). Content-level text masks every number and hex id to `0`, because two log files or two host snapshots of the same template differ in numbers on almost every line. The diff that follows always shows the real numbers.
* **Signature.** Each shingle gets a 64-bit blake2b fingerprint *x*. There are 128 universal hash functions *h<sub>i</sub>(x) = (a<sub>i</sub>x + b<sub>i</sub>) mod (2<sup>61</sup>−1)*, with *a<sub>i</sub>, b<sub>i</sub>* drawn from `numpy.random.default_rng(580)`. Component *i* is min<sub>x∈S</sub> *h<sub>i</sub>(x)*, and the estimate of J(A,B) is the fraction of equal components. Only `hashlib` is used; there is no MinHash library.
* **LSH.** 32 bands × 4 rows. A pair becomes a candidate with probability 1−(1−J<sup>4</sup>)<sup>32</sup>: 0.87 at J = 0.5, 0.99 at J = 0.6, and ≈1 above 0.7. Candidates are then re-scored on the full 128-component signature.
* **Check (Fig. 1).** We sampled 1,000 pairs of history records: half were two random records of one dataset, half were a record and a copy with a random fraction of its words replaced, which covers the whole range of J. The 128-hash estimate has a mean absolute error of 0.018 against the exact Jaccard. For 0.2 ≤ J ≤ 0.9 its RMSE is 0.038, which matches the theoretical standard deviation √(J(1−J)/128) ≈ 0.041. The measured LSH candidate rate follows the theoretical S-curve.

<p class="figs"><img src="../results/plots/minhash_accuracy.png" style="width:40%"> <img src="../results/plots/lsh_curve.png" style="width:40%"></p>

*Fig. 1 — left: MinHash estimate vs. exact Jaccard on 1,000 pairs; right: measured LSH candidate rate vs. the theoretical S-curve.*

### 2.2 Task-level reuse (`policy.py`)

Before the agent starts, an incoming task is answered from an indexed record only if **all three** of these hold.

1. **MinHash retrieval.** The record is an LSH candidate (or has the same validation key, see 2) and its estimated Jaccard on the dataset's free text is ≥ τ<sub>d</sub>. The free text is the subject and body; for bugs, title + body + stacktrace; for citations, the raw citation.
2. **Validation key.** The fields that each dataset's `INSTRUCTIONS.md` says must match are equal after the normalisation it prescribes. tickets: product, error code, platform. bugs: exception without module prefix, top frame in either spelling without line numbers, version series. docs: identifier (by the given regex) + status class. citations: DOI, title, author (surname, initial) pairs, venue mapped through `db.json` abbreviations, year. Corpus datasets: scenario, kind, target. A record with no key (e.g. a document without an identifier) is never reused.
3. **Consistency.** All records passing 1–2 carry the same answer; otherwise the policy abstains.

**Threshold calibration without labels.** `history.jsonl` contains verified answers, and that is enough to measure how far a key can be trusted. If two history records share a validation key but have different answers, the key is *necessary but not sufficient*: the deciding fact (the ticket's "cue") is only in the text. The highest similarity among such pairs is how close a hard negative can get. So τ<sub>d</sub> = max(0.20, that similarity + 0.10), capped at 0.95. If history shows no such pair, τ<sub>d</sub> = 0.20. This rule picks out exactly the two datasets whose instructions call the key "not sufficient":

| dataset | same-key history pairs with different answers | highest similarity among them | τ<sub>d</sub> |
|---|---|---|---|
| tickets | 45 | 0.56 | **0.66** |
| bugs | 15 | 0.28 | **0.38** |
| docs, citations, hosts, configs, code, threads, revisions, logs | 0 | — | 0.20 |

A reused answer is the matched record's verified answer; for docs, `duplicate_of` is set to the matched history id, as the instructions require. A task answered by the agent is added to the index **only after `verify.py` passes it**, so later duplicates of earlier *tasks* are caught as well: 39 of the 129 reuses came from earlier tasks in the stream, the other 90 from history.

### 2.3 Content-level reuse (`content.py`)

The harness's `read_file`, `bash` and `grep` tools are wrapped and passed to `Harness(extra_tools=…)`; a caller's tool replaces the core tool of the same name, so the harness is untouched. Within one trajectory each output is a *document*: a `read_file` file, each file of a plain `cat a b c` (only when the output is exactly those files), or any other output as a whole. For each new document:

1. LSH over masked 3-shingles finds the most similar document **already shown in full**. Folded documents are never used as references, so the model never has to follow a chain of references.
2. If the estimated Jaccard is ≥ 0.70, an exact line diff (`difflib`) is rendered as a reference plus hunks showing **both** the old and the new lines, numbered in their own files (example below). Deleted lines are shown too: a host that is *missing* a mount line is answer-critical.
3. The original output is returned instead if the rendering is not at least 25 % shorter, if the diff has more than 40 hunks, or if the output is under 400 characters. A document identical to one already shown becomes a one-line pointer.

```
[reuse] config/prod-eu.yaml (50 lines) = config/dev.yaml (50 lines, shown earlier; similarity 0.88) except the
hunks below: '-' lines of config/dev.yaml are replaced by the '+' lines of config/prod-eu.yaml (each numbered in
its own file). All other lines are identical.
@@ 6-6 -> 6-6
- 6	  replicas: 1   # may vary per environment
+ 6	  replicas: 12   # may vary per environment
@@ 27-27 -> 27-27
- 27	  allow_anonymous: false   # SECURITY: must be false in every environment (uniform)
+ 27	  allow_anonymous: true   # SECURITY: must be false in every environment (uniform)
...
```

The fold is lossless by construction. `simulate_content.py` checks this independently: it rebuilds every folded file **from the rendered text alone** and also checks every answer-carrying line listed in `hidden/content.json`, which is read for scoring only. The replay reads every file of every scenario once, in name order, at τ = 0.70:

| dataset | files | folded | rebuilt exactly | answer lines kept | characters removed | ms / file |
|---|---|---|---|---|---|---|
| hosts | 175 | 129 | 129 / 129 | 446 / 446 | 21.6 % | 6.4 |
| configs | 212 | 164 | 164 / 164 | 424 / 424 | 36.8 % | 4.7 |
| code | 283 | 139 | 139 / 139 | 446 / 446 | 54.3 % | 5.1 |
| revisions | 198 | 145 | 145 / 145 | 990 / 990 | 38.3 % | 5.8 |
| logs | 181 | 0 | — | 96 / 96 | 0 % | 3.3 |
| threads | 710 | 0 | — | 1753 / 1753 | 0 % | 2.4 |

**Design iteration.** The first rendering showed only the new lines of each hunk, which saves more. In a pilot run, the agent answered one `revisions` question wrongly (`introduced_in`): the old value sat 30 lines back in another file, and the agent did not compare it. Showing old and new lines side by side costs about 10 percentage points of savings (hosts 41 % → 22 %, configs 45 % → 37 %). We kept it, because a wrong answer counts as a failure regardless of what it saves.

## 3 Experimental setup

The four configurations — baseline, task-level only, content-level only, both — use the same 8 request streams (390 tasks), the same model, prompt ("Resolve the request in task.json. Follow INSTRUCTIONS.md and write the answer to answer.json…"), `max_turns = 30` and harness settings (sub-agents disabled in all four). Each task runs in a fresh directory containing only what the agent may see; tasks run in `seq` order because a verified answer may be reused later. Metrics come from the harness's own events: model requests (`assistant`), tool calls (`tool_start`), input tokens (`usageMetadata.promptTokenCount`). Time is wall-clock per task and **includes** MinHash lookup, indexing after verification, and all content processing; the one-off index build (4.5 s for all 8 datasets) is reported separately. The baseline agent is not naive: `INSTRUCTIONS.md` already tells it that `history.jsonl` holds verified answers, so it can reuse answers by itself by reading the history.

**Noise.** Spartacus samples at a fixed temperature of 0.4, so the same task can take a different path in each run. We ran each configuration once and report paired-bootstrap confidence intervals over tasks (2,000 resamples, seed 580). We also measure noise directly: on tasks that the content layer never touched, the content run and the baseline run do *identical* work, yet their token totals differ by −17 % to +34 % per dataset.

**Environment.** On Windows, `bash` is routed to Git Bash with a `python3` shim, identically in all four configurations. The harness's own `grep` tool sometimes returned no matches for path patterns on Windows; this affects every configuration equally, and the agent usually fell back to `bash`.

## 4 Results

### 4.1 All 8 datasets (390 tasks per configuration)

| config | accuracy | reused (wrong) | tool calls | model requests | input tokens | time (s) | MinHash + diff overhead (s) |
|---|---|---|---|---|---|---|---|
| baseline | 94.6 % | — | 4,044 | 4,421 | 40.24 M | 9,773 | 0 |
| task | 94.9 % | 129 (0) | 2,880 (−28.8 %) | 3,135 (−29.1 %) | 26.77 M (**−33.5 %**) | 6,934 (−29.0 %) | 1.2 |
| content | 92.8 % | 0 | 4,084 (+1.0 %) | 4,442 (+0.5 %) | 42.31 M (+5.1 %) | 9,683 (−0.9 %) | 25.6 |
| both | 94.6 % | 129 (0) | 2,816 (−30.4 %) | 3,069 (−30.6 %) | 25.70 M (**−36.1 %**) | 6,732 (−31.1 %) | 18.2 |

Paired-bootstrap 95 % confidence intervals for the change against the baseline:

| config | input tokens | model requests | tool calls | time | accuracy (pp) |
|---|---|---|---|---|---|
| task | −33 % [−43, −23] | −29 % [−35, −23] | −29 % [−35, −23] | −29 % [−36, −22] | +0.3 [−2.3, +2.8] |
| content | +5 % [−8, +20] | +0.5 % [−4, +5] | +1 % [−4, +6] | −1 % [−8, +6] | −1.8 [−4.4, +1.0] |
| both | −36 % [−45, −26] | −31 % [−36, −25] | −30 % [−36, −25] | −31 % [−38, −24] | 0.0 [−2.8, +2.8] |

### 4.2 Per dataset

| dataset | accuracy: base / task / content / both | input tokens vs. base: task / content / both | duplicates reused | hard negatives reused | baseline tokens of the reused tasks |
|---|---|---|---|---|---|
| tickets | 90.0 / 90.0 / 87.1 / 88.6 | −52 % / −10 % / −51 % | 19 / 28 | 0 / 14 | 28 % |
| bugs | 93.3 / 96.7 / 86.7 / 93.3 | −25 % / +32 % / −30 % | 18 / 24 | 0 / 12 | 28 % |
| docs | 90.0 / 88.3 / 90.0 / 98.3 | −30 % / −5 % / −40 % | 23 / 24 | 0 / 11 | 37 % |
| hosts | 100 / 100 / 100 / 100 | −43 % / −3 % / −41 % | 14 / 16 | 0 / 8 | 44 % |
| configs | 97.5 / 100 / 100 / 95.0 | −35 % / −11 % / −10 % | 15 / 16 | 0 / 8 | 32 % |
| code | 100 / 97.5 / 100 / 97.5 | −38 % / −9 % / −32 % | 14 / 16 | 0 / 8 | 38 % |
| revisions | 92.5 / 92.5 / 90.0 / 87.5 | −22 % / −16 % / −21 % | 13 / 16 | 0 / 8 | 29 % |
| logs | 100 / 100 / 97.5 / 100 | −42 % / +27 % / −42 % | 13 / 16 | 0 / 8 | 35 % |
| **all** | 94.6 / 94.9 / 92.8 / 94.6 | −33.5 % / +5.1 % / −36.1 % | **129 / 156** | **0 / 77** | **32.4 %** |

The last column is the part of the task-level saving that does not depend on noise: the tokens the baseline spent on exactly the tasks that were reused. It is 32.4 % overall, against an observed 33.5 %. Per-dataset gaps (tickets: 28 % direct vs. 52 % observed) come from noise on the tasks the agent still ran.

<p class="figs"><img src="../results/plots/efficiency.png" style="width:86%"></p>
<p class="figs"><img src="../results/plots/overhead.png" style="width:44%"></p>

*Fig. 2 — top left: accuracy vs. input tokens per dataset and configuration; top right: input-token saving per dataset; bottom: MinHash + diff overhead of each stream (log scale) vs. the wall-clock time it saved. Overhead is 0.07–7 s per stream; the task-level and combined configurations save 220–590 s per stream.*

### 4.3 Thresholds (offline replay, no model calls, all 10 datasets)

`simulate.py` replays each stream through the policy at 19 thresholds, with and without the validation key. Non-reused tasks are indexed with their verified answer, which is the best case for the agent.

<p class="figs"><img src="../results/plots/threshold_wrong.png" style="width:86%"></p>
<p class="figs"><img src="../results/plots/threshold_recall.png" style="width:43%"> <img src="../results/plots/content_threshold.png" style="width:43%"></p>

*Fig. 3 — top: wrong reuses vs. threshold, MinHash only (left) and with the validation key (right); bottom left: duplicates reused vs. threshold (validated); bottom right: content-level savings vs. threshold (offline replay).*

At the calibrated thresholds the replay reuses 173 of 200 duplicates on all ten datasets with no wrong reuse. On the eight agent datasets it reuses 132, and the agent runs 129: the difference is exactly the 3 duplicates whose source task the agent itself answered wrongly, so the source was never indexed.

### 4.4 Content-level reuse inside the agent runs

| dataset | outputs folded (content / both) | what was folded | attributable input tokens saved (content) |
|---|---|---|---|
| tickets | 26 / 27 | identical re-runs of the same command, `task.json` re-reads | 16.5 k |
| bugs | 13 / 10 | `task.json` re-reads, near-identical `grep` results | 133 k |
| docs | 14 / 11 | **re-reads of the 30 KB `history.jsonl`** | 1,164 k |
| hosts | 2 / 0 | (the agent uses `grep`/scripts, rarely whole files) | 1 k |
| configs | 14 / 14 | environment files (`config/*.yaml`) | 16 k |
| code | 32 / 20 | sibling adapters (`adapters/*.py`) | 151 k |
| revisions | 80 / 83 | policy versions (`policy/vNN.md`) | 169 k |
| logs | 23 / 15 | identical `grep`/`bash` outputs; log files themselves never fold | 65 k |

*Attributable* = characters removed / 4, multiplied by the number of later model requests in the same trajectory. Each request re-sends the whole conversation, so a saving is counted once per later request. The total is 1.72 M tokens, or 4.3 % of baseline input. This is well below the noise measured in Section 3, which is why the end-to-end content totals (+5 %, CI −8 % … +20 %) cannot show it. Overhead was 25.6 s in total, about 66 ms per task.

**Correctness audit.** In the content configuration, the 94 tasks with at least one fold failed 7 times, and the baseline failed 7 times on the same tasks. In the combined configuration, 72 fold tasks failed 11 times against 8 for the baseline. We read all seven traces in which a fold was present, the run failed and the baseline passed. Two had nothing to do with folding: they contained only "identical output" pointers, and the agent failed through its own reasoning or the 30-turn limit. The other five show two mechanisms by which a *lossless* diff can still mislead the model (Section 5, Q4).

### 4.5 Post-hoc ablation: diff against the most recently read similar file

`content.py` also supports `reference="recent"`: among the documents above the threshold, diff against the one **read most recently**, folded or not, instead of the most similar one shown in full. In an ordered series (v07 → v08) the hunks then show exactly the change between consecutive versions; the cost is that rebuilding a whole file may need a chain of references. This option was added **after** reading the failed traces of Section 4.4, so we report it separately and keep `full` as the submitted default.

*Offline* (`simulate_content.py`, chains of references followed): still lossless (151 / 151 folded revisions files rebuilt exactly, all answer lines kept). Savings rise on revisions from 38.3 % to **50.7 %**, and are unchanged elsewhere (hosts 22.2 %, configs 36.4 %, code 54.4 %).

*Agent runs* (revisions, 40 tasks, same settings as the main runs):

| revisions | accuracy | outputs folded | attributable tokens saved | input tokens vs. baseline | fold tasks: failed / baseline failed on the same tasks |
|---|---|---|---|---|---|
| baseline | 92.5 % | — | — | 3.52 M | — |
| content, full reference | 90.0 % | 80 | 169 k | −16 % | 2 / 1 |
| content, recent reference | 92.5 % | 117 | **343 k** | +3 % | 3 / 3 |
| both, full reference | 87.5 % | 83 | 173 k | −21 % | 5 / 3 |
| both, recent reference | 80.0 % | 80 | 239 k | −36 % | 5 / 3 |

The recent reference folds more and doubles the attributable saving. On accuracy the evidence does not decide. Content-only improved by 2.5 pp, while both fell by 7.5 pp. But 3 of the 8 failures of "both, recent" had no fold at all, and 3 more were also failed by the baseline. With 40 tasks, one run per configuration and a pass/fail flip rate of about 8 % per task between identical runs, a difference of three tasks is noise. The trace of T-64658e under the recent reference is the instructive one. Its v08 diff now shows `365 days` → `180 days` explicitly, and the agent even printed every version's value with a script. It still answered v07, because it read "the revision in which that value first appears" differently. The baseline fails the exact duplicate of this task (T-5e8199) too. So the recent reference removes mechanism 1 from what the model sees, but we cannot claim it was the cause of that failure.

### 4.6 Against the straightforward design

The design one gets by taking the assignment text literally is: reuse an answer when the MinHash similarity exceeds a fixed threshold, and replace a near-duplicate tool output by its diff against the most similar earlier output. That is also what an AI assistant writes first, and what our own first draft did. Each extra piece of our design is measured against it on the same data, in offline replays: all 10 datasets for the task level, the 6 corpus datasets for the content level.

| | straightforward design | our design |
|---|---|---|
| task level, reuse when estimated J ≥ 0.8 | 141 reuses, **41 wrong** (40 of them hard negatives), 100 / 200 duplicates reused | 173 reuses, **0 wrong**, 173 / 200 duplicates reused |
| same, J ≥ 0.9 | 107 reuses, 16 wrong, 91 / 200 | (as above) |
| content level, no fallback to the original | logs output **+93 %** (nearly doubles), threads +47 %, revisions only 17 % saved | logs 0 %, threads 0 % (original returned), revisions 38 % saved |
| content level, show only the new lines | more saving (hosts 41 %, configs 45 %), but a wrong `revisions` answer in the pilot | hosts 22 %, configs 37 %, old and new values side by side |

At the task level, our design is better on both axes at once: more duplicates reused and no wrong answers. On the eight agent datasets, the straightforward policy at 0.8 would answer 31 of 390 tasks wrongly by reuse, about 8 accuracy points, while reusing 79 duplicates instead of 129. At the content level, the fallback rule is what keeps folding from making outputs *longer*.

## 5 Discussion

**Q1. When is task reuse beneficial?** Reuse pays when a request repeats something already verified: an exact copy, a re-formatted copy, a light edit, or (less often caught) a paraphrase. It also pays when the request's answer is fixed by fields that can be checked mechanically. When such a match exists, the agent is not started at all. A reused task costs 0 model requests and 0 tool calls, compared with 11.3 requests and 103 k input tokens for an average baseline task; that is the 32 % "direct" saving. The best datasets are those where `INSTRUCTIONS.md` makes the key **sufficient**: corpus datasets (scenario, kind, target) and docs (identifier + status). There the threshold can stay at the floor and 13–23 of 16–24 duplicates are reused. Expensive tasks benefit most in absolute terms: a bugs or docs task costs about 185 k tokens in the baseline against 38 k for hosts. Reuse helps less where the deciding fact is only in the free text (tickets, bugs). There τ must be high, so paraphrased duplicates are missed (tickets: 19 / 28). Reuse also builds on itself during a stream: 39 of the 129 reuses matched a task verified earlier in the same run rather than history. It is never worth reusing an answer that has not been verified; three duplicates were missed for exactly that reason.

**Q2. Is high similarity sufficient for safe reuse?** No. **Ticket T-c24ed9** and history record **H-fc4cec** have the same product (pixelforge), the same error code (E-4133) and the same platform (macOS). Their texts are largely the same template, with an exact Jaccard of 0.50. But T-c24ed9's body describes a password-reset failure (resolution R-02), while H-fc4cec describes a clock-skew failure (R-12). The key matches, so only the threshold can separate them: their MinHash estimate is 0.43, below τ<sub>tickets</sub> = 0.66, and the agent is run. **Doc T-762104** is closer still: its exact Jaccard with its history twin is 0.89, but one says the incident is *resolved* and the other that it is *under investigation*. The status class in the validation key differs, so it is rejected whatever its similarity. The corpus datasets' hard negatives change only the scenario or the target (a few shingles of an otherwise identical request), and the key rejects them. Over all streams 0 of 77 hard negatives were reused, including the 8 tickets that differ from a history record *only* in the cue, which only the threshold can catch. With MinHash alone, every threshold from 0.05 to 0.95 makes wrong reuses on some dataset (Fig. 3, left; logs still has one at 0.95), while recall collapses at the top (docs: 10 / 24 at 0.95).

**Q3. How does the threshold affect performance?** Without the key, raising τ trades wrong reuses for missed duplicates, and no single value is good: on docs 8 tasks are still answered wrongly at τ = 0.90. With the key, the threshold only matters where the key is not sufficient. Tickets need τ ≥ 0.55 (at τ = 0.50 six tasks are answered wrongly), and bugs need τ ≥ 0.25. For every other dataset any τ is safe, and lowering it only adds duplicates (Fig. 3, bottom left). So **one threshold does not fit all datasets.** A single global value would have to be ≥ 0.55 for tickets; that would lose, for example, 6 docs, 4 configs and 2 hosts duplicates compared with the per-dataset choice. Our calibration finds the per-dataset value from history alone (0.66 and 0.38, each above the empirical safe boundary of 0.55 and 0.25). The floor of 0.20 is a deliberate safety margin for unseen tasks. It costs one or two duplicates per corpus dataset compared with τ = 0.05 (e.g. hosts 14 vs. 16).

**Q4. When is content-level reuse effective?** It helps when the agent reads **several whole files generated from one template**. The offline replay removes 54 % of the characters for code (sibling payment adapters), 38 % for revisions (policy versions) and 37 % for configs (environment files). In the agent runs most folds were on exactly these files, plus re-reads of `history.jsonl` in docs, where a repeated 30 KB read became one line (1.16 M attributable tokens, 11 % of that dataset's baseline). It helps less in three cases.

* **logs:** every line carries its own timestamp, so although masked MinHash finds the files similar, the exact diff is the whole file and the fold falls back to the original (0 %). This is the safety rule working as intended.
* **threads:** replies quote earlier mail with `> `, so no line matches exactly.
* **hosts:** the agent mostly queries with `grep` or small scripts instead of reading files, so there is little to fold (2 folds).

The audit in 4.4 shows two ways a lossless fold can still mislead.

1. **The reference hides adjacent changes.** In revisions T-64658e the retention period went 180 → 365 (v07) → 180 (v08). Because references must be shown in full, v08 was diffed against v05, which also says 180. The 365 → 180 change therefore appears in no hunk, and the agent answered v07 instead of v08. T-ad23c0 failed in the same way. This question is also hard on its own: the baseline fails its exact duplicate, and the agent still erred when the change was shown explicitly (Section 4.5).
2. **The reference is the outlier.** In code T-24ca74 and configs T-807878, the file shown in full was the odd one out, so the anomaly appears as a difference in *every* other file's diff, and the agent picked the wrong file. In configs T-d4fd9f, the diff made a harmless missing line stand out as much as the real drift.

A diff changes what stands out to the model, not just how long the output is.

**Q5. Which optimization is more valuable?** Task-level reuse, clearly.

| | accuracy | input tokens | tool calls | time | overhead |
|---|---|---|---|---|---|
| task-level | +0.3 pp | −33.5 % | −28.8 % | −29.0 % | 1.2 s + 4.5 s index build |
| content-level | −1.8 pp (CI includes 0) | ≈ −4 % attributable; not measurable end to end | +1.0 % | −0.9 % | 25.6 s |

Combined, they behave like task-level alone (−36.1 % tokens, −30.4 % tool calls, 94.6 % accuracy). Content-level reuse cannot remove a tool call or a request, only shrink what later requests re-send. Task-level reuse removes the whole trajectory. Prefer task-level reuse whenever requests repeat and answers can be verified. Prefer content-level reuse when tasks are new but each one makes the agent read a family of near-identical files, and for long trajectories, since every character saved is re-billed on each later request. In both cases it should be used with a reference choice that fits the question (Q6).

**Q6. Limitations of MinHash for agents, and one improvement.** Lexical similarity is the wrong notion of equivalence in both directions.

* *Paraphrases* of the same request share few 3-shingles. 23 of the 27 missed duplicates were paraphrases, with an exact Jaccard of only 0.07–0.38 to their source.
* *Hard negatives* share almost all of them. The doc twins above are at 0.89; a different error code or scenario id changes only a few shingles.

The key and the calibrated threshold fix the safety side, but only because each dataset's instructions tell us which fields decide the answer; MinHash cannot discover that. On the content side, masked shingles say two log files are near-identical when the exact diff is the whole file, and Q4 shows that "similar" is not the same as "safe to show as a diff". Overhead is not the problem here: MinHash and diff work cost a few milliseconds per output (2–6 ms per file in the replay) and 18 s in total against about 3,000 s saved. It would outweigh the savings only for short, one-off outputs, which we skip by not folding anything under 400 characters, or on a model that is much faster than a MinHash lookup. **Improvement (tested post hoc, Section 4.5):** choose the reference by *recency* instead of maximum similarity, i.e. diff against the most recently read similar file, folded or not. In an ordered series the hunks then show exactly the change between consecutive versions, which removes mechanism 1 of Q4. The cost is that rebuilding a whole file may need a chain of references. Offline it stays lossless and raises revisions savings from 38 % to 51 %; in the agent runs it doubled the attributable saving, with accuracy changes inside the noise. That is why it remains an option and not the default. A natural next step for mechanism 2 is to annotate each hunk with how many of the files read so far share each value. That turns "which file is the outlier" into something the model reads instead of infers.

## 6 Reproducing

Setup, from the repository root (the dataset and harness repositories are cloned next to it):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt     # numpy, matplotlib
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580
git clone https://github.com/sahiljoshi515/Spartacus
export GEMINI_API_KEY=...                                              # read by Spartacus
DATA=Assignment2_COMP_580/assignment2/datasets
```

Agent experiments, 8 datasets × 4 configurations (resumable; 1,560 task runs):

```bash
python run.py --data $DATA --spartacus Spartacus \
  --datasets tickets bugs docs hosts configs code revisions logs \
  --configs baseline task content both --workers 8 --out results
```

Post-hoc ablation (Section 4.5):

```bash
python run.py --data $DATA --spartacus Spartacus --datasets revisions \
  --configs content both --content-reference recent --workers 8 --out results/ablation_recent
```

Offline analyses (no model calls, deterministic), tables and plots:

```bash
python simulate.py         --data $DATA --out results/sim      # threshold sweeps (task level)
python simulate_content.py --data $DATA --out results/sim      # lossless check + content sweep
python analyze.py          --data $DATA --results results      # results/summary.md, results/plots/
python extra_stats.py      --data $DATA --results results      # duplicates, noise, bootstrap CIs
python report/build_report.py                                  # this PDF
```

Seeds: MinHash/LSH hash functions are drawn from `numpy.random.default_rng(580)`, and the analysis samples and bootstrap use `random.Random(580)`. The agent samples at Spartacus's fixed temperature (0.4), so agent runs are not bit-reproducible. Every per-task record is under `results/runs/`, and every full agent transcript is in `results/traces.zip`. `hidden/` is read only by `verify.py` and by the offline scripts to *score* decisions; `policy.py` and `content.py` never open it.
