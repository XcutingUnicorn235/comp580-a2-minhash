"""Extra statistics for the report (reads results/runs; hidden labels are used for scoring only).

    python extra_stats.py --data <repo>/assignment2/datasets --results results
"""
import argparse
import json
import os

DS = ["tickets", "bugs", "docs", "hosts", "configs", "code", "revisions", "logs"]


def load(results, config, d):
    p = os.path.join(results, "runs", config, d + ".jsonl")
    return {r["tid"]: r for r in map(json.loads, open(p, encoding="utf-8"))}


def folds(r):
    c = r.get("content") or {}
    return c.get("folded", 0) + c.get("identical", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    out = {}
    for d in DS:
        b = load(a.results, "baseline", d)
        t = load(a.results, "task", d)
        c = load(a.results, "content", d)
        bo = load(a.results, "both", d)
        labels = json.load(open(os.path.join(a.data, d, "hidden", "labels.json"), encoding="utf-8"))
        dups = [k for k, v in labels.items() if v.get("dup_of")]
        hard = [k for k, v in labels.items() if v.get("hard_negative_of") and not v.get("dup_of")]
        reused = {k for k, r in t.items() if r["reused_from"]}
        btot = sum(r["input_tokens"] for r in b.values())
        # 1. direct saving: baseline tokens spent on the tasks that task-level reuse answered
        direct = sum(b[k]["input_tokens"] for k in reused) / btot
        # residual: agent-run tasks, task config vs baseline (same work, so pure run-to-run noise)
        agent = [k for k in t if k not in reused]
        resid = sum(t[k]["input_tokens"] for k in agent) / sum(b[k]["input_tokens"] for k in agent) - 1
        # 2. content noise: tasks the content layer never touched
        untouched = [k for k in c if folds(c[k]) == 0]
        touched = [k for k in c if folds(c[k]) > 0]
        noise = sum(c[k]["input_tokens"] for k in untouched) / sum(b[k]["input_tokens"] for k in untouched) - 1
        tch = (sum(c[k]["input_tokens"] for k in touched) / sum(b[k]["input_tokens"] for k in touched) - 1) if touched else None
        attrib = sum((c[k].get("content") or {}).get("attributable_tokens_saved", 0) for k in c)
        out[d] = {
            "tasks": len(t), "duplicates": len(dups), "dup_reused": len(reused & set(dups)),
            "reused": len(reused), "reused_not_dup": len(reused - set(dups)),
            "from_history": sum(t[k]["reused_from"].startswith("H-") for k in reused),
            "from_task": sum(t[k]["reused_from"].startswith("T-") for k in reused),
            "hard_negatives": len(hard), "hard_neg_reused": len(reused & set(hard)),
            "reused_wrong": sum(not t[k]["passed"] for k in reused),
            "direct_saving": round(direct, 4), "agent_task_noise": round(resid, 4),
            "content_untouched_tasks": len(untouched), "content_untouched_noise": round(noise, 4),
            "content_touched_tasks": len(touched),
            "content_touched_delta": None if tch is None else round(tch, 4),
            "content_attributable_share": round(attrib / btot, 4),
            "both_reused": sum(1 for r in bo.values() if r["reused_from"]),
        }
    json.dump(out, open(os.path.join(a.results, "extra_stats.json"), "w"), indent=1)
    keys = ["duplicates", "dup_reused", "reused_not_dup", "from_history", "from_task", "hard_negatives",
            "hard_neg_reused", "reused_wrong", "direct_saving", "agent_task_noise", "content_untouched_tasks",
            "content_untouched_noise", "content_touched_tasks", "content_touched_delta", "content_attributable_share"]
    print("dataset", *keys)
    for d, s in out.items():
        print(d, *[s[k] for k in keys])
    boot = bootstrap(a.results)
    json.dump(boot, open(os.path.join(a.results, "bootstrap.json"), "w"), indent=1)
    for c, v in boot.items():
        print("bootstrap", c, v)




def bootstrap(results, n=2000, seed=580):
    """Paired bootstrap (resampling tasks) of the overall change vs. baseline, per config."""
    import random
    rng = random.Random(seed)
    pairs = {c: [] for c in ("task", "content", "both")}
    for d in DS:
        b = load(results, "baseline", d)
        for c in pairs:
            x = load(results, c, d)
            pairs[c] += [(b[k], x[k]) for k in b if k in x]
    out = {}
    for c, ps in pairs.items():
        res = {}
        for m in ("input_tokens", "model_requests", "tool_calls", "seconds", "passed"):
            def stat(sample):
                sb = sum(float(p[0][m]) for p in sample)
                sx = sum(float(p[1][m]) for p in sample)
                return (sx - sb) / len(sample) if m == "passed" else sx / sb - 1
            boots = sorted(stat([rng.choice(ps) for _ in ps]) for _ in range(n))
            res[m] = [round(stat(ps), 4), round(boots[int(.025 * n)], 4), round(boots[int(.975 * n)], 4)]
        out[c] = res
    return out


if __name__ == "__main__":
    main()
