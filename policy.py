"""Task-level reuse: answer an incoming task from a verified one, or decline.

A task is reused only when all three hold for some indexed record:

  1. MinHash retrieval. The record is an LSH candidate whose estimated Jaccard (word
     3-shingles of the dataset's free text, 128 hashes) is at least the dataset's
     threshold. Records with the same validation key are scored as candidates too, so a
     low threshold can still be applied to a paraphrase that LSH would not retrieve.
  2. Validation. The record's *validation key* (the visible fields INSTRUCTIONS.md says
     must match, normalised the way it says) equals the task's. This is what rejects
     hard negatives that flip a field: another platform, scenario, status word, year...
  3. Consistency. Every record passing 1-2 carries the same answer; if two disagree the
     policy abstains and the agent runs.

The threshold is calibrated per dataset from history alone (no labels are read): any two
history records with the same validation key but different verified answers prove that
the key is *not* sufficient on this dataset (the deciding fact lives in the text), and the
highest similarity among such pairs is the similarity a hard negative can reach. The
threshold is set above it (+ MARGIN), never below FLOOR. Datasets whose history shows no
such pair get FLOOR: there the key decides and similarity only has to rule out noise.

Newly answered tasks enter the index only after the verifier passes them (`add`).
"""

import json
import os
import re

import minhash

FLOOR = 0.20        # minimum similarity for any reuse, even with a matching key
MARGIN = 0.10       # head-room above the most similar same-key/different-answer history pair
CEIL = 0.95         # never demand more than this (exact and reformatted copies score 1.0)


def _n(value):
    """Case/punctuation-insensitive form: E-1042, e1042 and 'E 1042' are one code."""
    return re.sub(r"[^a-z0-9]", "", str(value if value is not None else "").lower())


# --- validation keys: one function per dataset, transcribed from its INSTRUCTIONS.md ---

def _key_tickets(r):
    return (_n(r["product"]), _n(r["error_code"]), _n(r["platform"]))


def _frame(frame):
    frame = str(frame).strip().lower().replace(".py::", ".").replace("/", ".").replace("::", ".")
    return re.sub(r":\d+$", "", frame)


def _series(version):
    m = re.search(r"(\d+)\.(\d+)", str(version))
    return "%s.%s" % m.groups() if m else _n(version)


def _key_bugs(r):
    return (_n(str(r["exception"]).split(".")[-1]), _frame(r["top_frame"]), _series(r["version"]))


_DOC_ID = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.I)
_DOC_CLASS = [("approved", r"approv|authori[sz]"), ("rejected", r"reject|declin"),
              ("request", r"request|pending"), ("resolved", r"resolv|closed"),
              ("open", r"ongoing|under investigation"), ("final", r"effective|in force"),
              ("draft", r"draft|for comment")]


def _key_docs(r):
    m = _DOC_ID.search(r["title"]) or _DOC_ID.search(r["body"])
    ident = m.group(0).upper() if m else None
    body = " ".join(r["body"].lower().split())          # "under\ninvestigation" is one phrase
    status = next((name for name, stem in _DOC_CLASS if re.search(stem, body)), None)
    return (ident, status) if ident else None       # no identifier: nothing to validate against


def _author(name):
    name = str(name).strip()
    if "," in name:
        surname, given = [p.strip() for p in name.split(",", 1)]
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    return (_n(surname), _n(given)[:1])


def _make_key_citations(env):
    venues = {}
    with open(os.path.join(env, "db.json"), encoding="utf-8") as fh:
        for v in json.load(fh)["venues"]:
            for alias in [v["name"]] + v["abbrev"]:
                venues[_n(alias)] = _n(v["abbrev"][0])

    def key(r):
        c = r["citation"]
        doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/|^doi:\s*", "", str(c.get("doi") or "").strip().lower())
        return (doi.rstrip(". "), _n(c["title"]), tuple(_author(a) for a in c["authors"]),
                venues.get(_n(c["venue"]), _n(c["venue"])), str(c["year"]))
    return key


def _key_corpus(r):
    if "scenario" not in r or "kind" not in r:
        return None                                 # unknown schema: never reuse
    return (_n(r["scenario"]), _n(r["kind"]), _n(r.get("target")))


# --- per-dataset spec: free text for MinHash, validation key, where history keeps its answer ---

CORPUS = ("hosts", "configs", "code", "threads", "revisions", "logs")
TEXT_FIELDS = {"tickets": ("subject", "body"), "bugs": ("title", "body", "stacktrace"),
               "docs": ("title", "body"), "citations": ("raw",)}
HISTORY_ANSWER = {
    "tickets": lambda h: {"resolution_id": h["resolution_id"]},
    "bugs": lambda h: {"component": h["component"], "root_cause": h["root_cause"]},
    "docs": lambda h: {"category": h["category"], "duplicate_of": h["hid"]},
    "citations": lambda h: h["verdict"],
}
KEYS = {"tickets": _key_tickets, "bugs": _key_bugs, "docs": _key_docs}


class TaskReuse:
    def __init__(self, dataset, env_dir, threshold=None, validate=True):
        self.dataset = dataset
        self.text_fields = TEXT_FIELDS.get(dataset, ("subject", "body"))
        if dataset == "citations":
            self.key = _make_key_citations(env_dir)
        else:
            self.key = KEYS.get(dataset, _key_corpus)
        self.history_answer = HISTORY_ANSWER.get(dataset, lambda h: h["answer"])
        self.validate = validate
        self.index = minhash.LSHIndex()
        self.records = {}                     # id -> (key, answer)
        self.by_key = {}                      # key -> [ids]
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as fh:
            history = [json.loads(line) for line in fh if line.strip()]
        for h in history:
            try:
                self._insert(h["hid"], h, self.history_answer(h))
            except (KeyError, TypeError, AttributeError):
                continue                             # malformed record: just not reusable
        self.calibration = self._calibrate()
        self.threshold = threshold if threshold is not None else self.calibration["threshold"]

    def text(self, record):
        return "\n".join(str(record.get(f, "")) for f in self.text_fields)

    def _insert(self, rid, record, answer):
        key = self.key(record)
        self.index.add(rid, minhash.signature(minhash.shingles(self.text(record))))
        self.records[rid] = (key, answer)
        self.by_key.setdefault(key, []).append(rid)

    def _calibrate(self):
        """Highest similarity between same-key history records with different answers."""
        worst, conflicts = 0.0, 0
        for ids in self.by_key.values():
            for i, a in enumerate(ids):
                for b in ids[i + 1:]:
                    if self.records[a][1] != self.records[b][1]:
                        conflicts += 1
                        worst = max(worst, minhash.estimate(self.index.sigs[a], self.index.sigs[b]))
        threshold = min(CEIL, max(FLOOR, worst + MARGIN)) if conflicts else FLOOR
        return {"key_conflicts": conflicts, "max_conflict_sim": round(worst, 3),
                "threshold": round(threshold, 3)}

    def lookup(self, task):
        """Return (answer, record_id, similarity) for a safe reuse, else None."""
        try:
            key = self.key(task)
        except (KeyError, TypeError, AttributeError):
            return None
        if key is None and self.validate:
            return None
        sig = minhash.signature(minhash.shingles(self.text(task)))
        scored = dict(self.index.query(sig))
        for rid in self.by_key.get(key, ()):              # same-key records are always scored
            scored.setdefault(rid, minhash.estimate(sig, self.index.sigs[rid]))
        ok = [(rid, s) for rid, s in scored.items()
              if s >= self.threshold and (not self.validate or self.records[rid][0] == key)]
        if not ok:
            return None
        answers = {json.dumps(self.records[rid][1], sort_keys=True) for rid, _ in ok}
        if len(answers) > 1:                               # verified records disagree: abstain
            return None
        rid, sim = max(ok, key=lambda x: (x[1], x[0]))
        return self.records[rid][1], rid, sim

    def add(self, task, answer):
        """Index a task whose answer the verifier has passed."""
        try:
            self._insert(task["tid"], task, answer)
        except (KeyError, TypeError, AttributeError):
            pass
