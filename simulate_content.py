"""Offline check of content.py (no model calls): read every file of every scenario in order.

For each corpus dataset and threshold, every scenario's files are passed through
ContentReuse exactly as `read_file` would return them. We measure how much text is
saved and verify, by *parsing the rendered text back*, that reference + diff reconstructs
every folded file exactly, and that every answer-carrying line listed in
hidden/content.json (read for scoring only) is recoverable.

    python simulate_content.py --data ../repo/Assignment2_COMP_580/assignment2/datasets --out results/sim
"""

import argparse
import json
import os
import re

import content

CORPUS = ["hosts", "configs", "code", "threads", "revisions", "logs"]
SWEEP = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
_HUNK = re.compile(r"^@@ (\d+-\d+|\(none, after line (\d+)\)) -> ")
_REF = re.compile(r"^\[reuse\] (.+?) (?:\(\d+ lines\) =|is identical to) (.+?)(?:, shown| \(\d+ lines, )")


def unfold(rendered, shown):
    """Rebuild a document from its rendered fold, using only the text the model saw."""
    m = _REF.match(rendered)
    ref = shown[m.group(2)]
    if _identical(rendered):
        return list(ref)
    out, p = [], 0
    for line in rendered.split("\n")[1:]:
        h = _HUNK.match(line)
        if h:
            span = h.group(1)
            i1, i2 = (int(h.group(2)), int(h.group(2))) if h.group(2) else \
                (int(span.split("-")[0]) - 1, int(span.split("-")[1]))
            out += ref[p:i1]
            p = i2
        elif line.startswith("+ "):
            out.append(line[2:].split("\t", 1)[1])
    return out + ref[p:]


def _identical(rendered):
    return " is identical to " in rendered.split("\n")[0]


def scenario_files(root):
    for base, _, names in os.walk(root):
        for n in sorted(names):
            yield os.path.relpath(os.path.join(base, n), root).replace(os.sep, "/")


def run(data, name, threshold, reference="full"):
    env = os.path.join(data, name, "env", "scenarios")
    hidden = json.load(open(os.path.join(data, name, "hidden", "content.json"), encoding="utf-8"))
    tot = {"files": 0, "folded": 0, "identical": 0, "chars_in": 0, "chars_out": 0,
           "lossless": 0, "answer_lines": 0, "answer_lines_recovered": 0, "seconds": 0.0}
    for scen in sorted(os.listdir(env)):
        root = os.path.join(env, scen)
        reuse = content.ContentReuse(root, threshold=threshold, reference=reference)
        shown = {}
        answer_lines = hidden.get(scen, {}).get("answer_lines", {})
        for rel in sorted(scenario_files(root)):
            lines = open(os.path.join(root, rel), encoding="utf-8").read().splitlines()
            original = "\n".join("%d\t%s" % (i, l) for i, l in enumerate(lines, 1))
            out = reuse.process("read_file", {"path": rel}, original)
            tot["files"] += 1
            if out.startswith("[reuse]"):
                rebuilt = unfold(out, shown)
                tot["lossless"] += rebuilt == lines
                tot["identical" if _identical(out) else "folded"] += 1
                if reference == "recent":       # a folded file may be the next reference
                    shown[rel] = rebuilt
            else:
                shown[rel] = lines
                rebuilt = lines
            for n in answer_lines.get(rel, []):
                tot["answer_lines"] += 1
                tot["answer_lines_recovered"] += n <= len(rebuilt) and rebuilt[n - 1] == lines[n - 1]
        for k in ("chars_in", "chars_out", "seconds"):
            tot[k] += reuse.stats[k]
    tot["saving"] = round(1 - tot["chars_out"] / tot["chars_in"], 4)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/sim")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for name in CORPUS:
        res[name] = {str(t): run(args.data, name, t) for t in SWEEP}
        d = res[name][str(content.THRESHOLD)]
        print("%-10s tau=%.2f files %3d folded %3d identical %2d lossless %3d/%3d  answer lines %d/%d  "
              "saving %.1f%%  %.1f ms/file" % (
                  name, content.THRESHOLD, d["files"], d["folded"], d["identical"], d["lossless"],
                  d["folded"] + d["identical"], d["answer_lines_recovered"], d["answer_lines"],
                  100 * d["saving"], 1000 * d["seconds"] / d["files"]))
    json.dump({"thresholds": SWEEP, "runs": res}, open(os.path.join(args.out, "content_sweep.json"), "w"), indent=1)
    # post-hoc ablation: diff against the most recently read similar file (see content.py)
    abl = {name: run(args.data, name, content.THRESHOLD, reference="recent") for name in CORPUS}
    for name, d in abl.items():
        print("%-10s recent-reference  folded %3d identical %2d lossless %3d/%3d  answer lines %d/%d  saving %.1f%%" % (
            name, d["folded"], d["identical"], d["lossless"], d["folded"] + d["identical"],
            d["answer_lines_recovered"], d["answer_lines"], 100 * d["saving"]))
    json.dump(abl, open(os.path.join(args.out, "content_recent_reference.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
