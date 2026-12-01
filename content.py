"""Content-level reuse: fold a tool output into "an earlier output + its exact diff".

Within one trajectory every file-reading tool output is a *document*: `read_file` yields
the file; `bash` yields its output, split per file when the command is a plain `cat` of
several files; `grep` yields its output. For each new document:

  1. MinHash (word 3-shingles with numbers masked, 128 hashes) + LSH finds the most
     similar document already shown to the model *in full* (references are never folded
     documents themselves, so the model never has to chase a chain).
  2. If its estimated Jaccard >= THRESHOLD, an exact line diff (difflib) is computed and
     the document is rendered as a reference plus every differing line, with line numbers
     on both sides, marked `[reuse]` as INSTRUCTIONS.md announces. Numbers, identifiers and
     changed settings are therefore never dropped: the reference plus the diff
     reconstructs the document byte for byte (see `reconstruct`, used by the tests).
  3. If the rendering is not at least MIN_SAVING shorter than the original, or the diff is
     too fragmented to be read safely (more than MAX_HUNKS hunks), the original is returned.

A document identical to one already shown is replaced by a one-line pointer to it.

reference="recent" (post-hoc ablation, not the submitted default): among the documents above
the threshold, diff against the one read most recently, folded or not. In an ordered series
(policy v07 -> v08) the hunks are then exactly the change between consecutive versions; the
price is that rebuilding a whole file may need a chain of references.
"""

import difflib
import glob
import os
import re
import shlex
import time

import minhash

THRESHOLD = 0.70      # estimated Jaccard needed before a diff is even attempted
MIN_SAVING = 0.25     # the folded text must be at least 25% shorter than the original
MAX_HUNKS = 40        # a diff with more hunks than this is noise, not a near-duplicate
MIN_CHARS = 400       # short outputs are cheaper to resend than to reason about

_NUMBERED = re.compile(r"^\d+\t")


class ContentReuse:
    def __init__(self, workdir, threshold=THRESHOLD, min_saving=MIN_SAVING, reference="full"):
        self.workdir = workdir
        self.threshold, self.min_saving = threshold, min_saving
        self.reference = reference       # "full": most similar document shown in full; "recent": see above
        self.index = minhash.LSHIndex()
        self.docs = {}                   # doc id -> list of lines, for documents usable as references
        self.order = {}                  # doc id -> when it was last read ("recent" mode)
        self.folded_ids = set()
        self._clock = 0
        self.stats = {"outputs": 0, "folded": 0, "identical": 0, "chars_in": 0, "chars_out": 0,
                      "seconds": 0.0}
        self.last_saving = 0             # chars saved on the latest output (read by the runner)

    # ---- entry point used by the tool wrappers ----
    def process(self, tool_name, args, output):
        start = time.perf_counter()
        output = str(output)
        try:
            if output.startswith(("ERROR", "BLOCKED")):
                result = output
            elif tool_name == "read_file":
                lines = [_NUMBERED.sub("", l, count=1) for l in output.split("\n")]
                result = self._document(str(args.get("path")), lines, output)
            elif tool_name == "bash":
                result = self._bash(str(args.get("command", "")), output)
            else:
                result = self._document("%s %s" % (tool_name, sorted(args.items())),
                                        output.split("\n"), output)
        except Exception:                # never let the optimisation break a tool call
            result = output
        self.stats["outputs"] += 1
        self.stats["chars_in"] += len(output)
        self.stats["chars_out"] += len(result)
        self.stats["seconds"] += time.perf_counter() - start
        self.last_saving = len(output) - len(result)
        return result

    def _bash(self, command, output):
        """`cat a b c`: fold each file separately; any other command is one document."""
        files = self._cat_files(command)
        if files:
            texts = []
            for path in files:
                with open(os.path.join(self.workdir, path), encoding="utf-8", errors="replace") as fh:
                    texts.append(fh.read())
            if "".join(texts).strip() == output.strip():   # the output is exactly those files
                parts = [self._document(p, t.split("\n"), "==> %s <==\n%s" % (p, t.rstrip("\n")),
                                        label="==> %s <==\n" % p)
                         for p, t in zip(files, texts)]
                return "\n".join(parts)
        return self._document("bash: " + command, output.split("\n"), output)

    def _cat_files(self, command):
        try:
            words = shlex.split(command)
        except ValueError:
            return None
        if len(words) < 2 or words[0] != "cat" or any(w.startswith("-") or w in "|;&><" for w in words[1:]):
            return None
        files = []
        for w in words[1:]:
            hits = sorted(glob.glob(os.path.join(self.workdir, w)))
            files += [os.path.relpath(h, self.workdir).replace(os.sep, "/") for h in hits if os.path.isfile(h)]
        return files if len(files) >= 1 else None

    # ---- the fold itself ----
    def _document(self, doc_id, lines, original, label=""):
        text = "\n".join(lines)
        sig = minhash.signature(minhash.shingles(text, mask_numbers=True))
        result = original
        if len(original) >= MIN_CHARS:
            cands = self.index.query(sig, self.threshold)
            if self.reference == "recent":
                cands = sorted(cands, key=lambda c: -self.order[c[0]])
            for ref_id, sim in cands:
                ref = self.docs[ref_id]
                if ref == lines:
                    self.stats["identical"] += 1
                    result = "%s[reuse] %s is identical to %s, shown earlier (%d lines)." % (
                        label, doc_id, ref_id, len(lines))
                    break
                folded = self._fold(doc_id, lines, ref_id, ref, sim)
                if folded and len(label) + len(folded) <= (1 - self.min_saving) * len(original):
                    self.stats["folded"] += 1
                    result = label + folded
                break                    # only one reference is tried
        if result is original or self.reference == "recent":
            if doc_id not in self.docs:  # it may serve as a reference later
                self.docs[doc_id] = lines
                self.index.add(doc_id, sig)
            self._clock += 1
            self.order[doc_id] = self._clock
            if result is not original:
                self.folded_ids.add(doc_id)
        return result

    def _fold(self, doc_id, lines, ref_id, ref, sim):
        ops = [op for op in diff_ops(ref, lines) if op[0] != "equal"]
        if len(ops) > MAX_HUNKS:
            return None
        shown = "read earlier as a diff" if ref_id in self.folded_ids else "shown earlier"
        out = ["[reuse] %s (%d lines) = %s (%d lines, %s; similarity %.2f) except the "
               "hunks below: '-' lines of %s are replaced by the '+' lines of %s (each numbered in "
               "its own file). All other lines are identical." % (
                   doc_id, len(lines), ref_id, len(ref), shown, sim, ref_id, doc_id)]
        for tag, i1, i2, j1, j2 in ops:
            out.append("@@ %s -> %s" % (_span(i1, i2), _span(j1, j2)))
            # old and new side by side: a changed value is visible without looking back
            out += ["- %d\t%s" % (i + 1, ref[i]) for i in range(i1, i2)]
            out += ["+ %d\t%s" % (j + 1, lines[j]) for j in range(j1, j2)]
        return "\n".join(out)


def diff_ops(ref, lines):
    return difflib.SequenceMatcher(None, ref, lines, autojunk=False).get_opcodes()


def reconstruct(ref, ops, lines_added):
    """Rebuild a document from its reference and diff ops (equal ops copied from ref)."""
    out = []
    for tag, i1, i2, j1, j2 in ops:
        out += ref[i1:i2] if tag == "equal" else lines_added[j1:j2]
    return out


def _span(a, b):
    return "%d-%d" % (a + 1, b) if b > a else "(none, after line %d)" % a


def wrap_tools(tools, reuse, names=("read_file", "bash", "grep")):
    """Copies of the harness's tools whose outputs pass through `reuse.process`.

    Passed to Harness(extra_tools=...): a caller's tool replaces the core tool of the same
    name, so the harness itself is not modified.
    """
    from spartacus.tools import Tool

    def wrapped(t):
        return Tool(t.name, t.spec, lambda **kw: reuse.process(t.name, kw, t.run(**kw)))
    return [wrapped(t) for t in tools if t.name in names]
