"""Offline analysis (no model calls): replay each request stream through the policy.

For every task in `seq` order the policy decides reuse or not; a reused answer is graded
by the dataset's own verify.py. A non-reused task is assumed solved correctly by the
agent and indexed (the best case for the agent, so every wrong reuse counted here is the
policy's fault). hidden/ is read only to *score* decisions, through verify.py and
pairs/labels, never to make them.

    python simulate.py --data ../repo/Assignment2_COMP_580/assignment2/datasets --out results/sim
"""

import argparse
import importlib.util
import json
import os

import policy

DATASETS = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "threads", "revisions", "logs"]
SWEEP = [round(0.05 * i, 2) for i in range(1, 20)]


def load_verifier(data, name):
    spec = importlib.util.spec_from_file_location("verify_" + name, os.path.join(data, name, "verify.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_tasks(data, name):
    inc = os.path.join(data, name, "env", "incoming")
    tasks = [json.load(open(os.path.join(inc, f), encoding="utf-8")) for f in sorted(os.listdir(inc))]
    return sorted(tasks, key=lambda t: t["seq"])


def replay(data, name, threshold=None, validate=True, verifier=None):
    labels = json.load(open(os.path.join(data, name, "hidden", "labels.json"), encoding="utf-8"))
    pol = policy.TaskReuse(name, os.path.join(data, name, "env"), threshold, validate)
    stats = {"tasks": 0, "duplicates": 0, "hard_negatives": 0, "reused": 0, "wrong": 0,
             "dup_reused": 0, "wrong_on_hard_negative": 0, "threshold": pol.threshold}
    wrong_examples = []
    for task in load_tasks(data, name):
        lab = labels[task["tid"]]
        stats["tasks"] += 1
        stats["duplicates"] += lab["dup_of"] is not None
        stats["hard_negatives"] += lab["hard_negative_of"] is not None
        hit = pol.lookup(task)
        if hit:
            answer, rid, sim = hit
            ok = all(passed for passed, _ in verifier.grade(task["tid"], answer).values())
            stats["reused"] += 1
            stats["dup_reused"] += ok and lab["dup_of"] is not None
            if not ok:
                stats["wrong"] += 1
                stats["wrong_on_hard_negative"] += lab["hard_negative_of"] is not None
                wrong_examples.append({"tid": task["tid"], "matched": rid, "sim": round(sim, 3),
                                       "hard_negative_of": lab["hard_negative_of"],
                                       "differs_in": lab.get("differs_in")})
            pol.add(task, answer if ok else lab["answer"])
        else:
            pol.add(task, lab["answer"])            # stands in for "agent solved, verifier passed"
    stats["calibration"] = pol.calibration
    stats["wrong_examples"] = wrong_examples[:5]
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/sim")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary, sweep = {}, {}
    for name in args.datasets:
        ver = load_verifier(args.data, name)
        summary[name] = replay(args.data, name, verifier=ver)
        sweep[name] = {"validated": [replay(args.data, name, t, True, ver) for t in SWEEP],
                       "minhash_only": [replay(args.data, name, t, False, ver) for t in SWEEP]}
        s = summary[name]
        print("%-10s tau=%.2f reused %2d/%2d (dups %2d, dup-reused %2d) wrong %d  calib=%s" % (
            name, s["threshold"], s["reused"], s["tasks"], s["duplicates"], s["dup_reused"], s["wrong"],
            s["calibration"]))
    json.dump(summary, open(os.path.join(args.out, "policy_summary.json"), "w"), indent=1)
    json.dump({"thresholds": SWEEP, "runs": sweep}, open(os.path.join(args.out, "threshold_sweep.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
