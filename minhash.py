"""MinHash signatures and an LSH index over word 3-shingles.

* Shingles: lower-cased alphanumeric tokens, 3 consecutive tokens per shingle.
  `mask_numbers=True` collapses every number (and hex id such as a build hash) to "0",
  which the content layer uses: two log files that differ only in timestamps are the same
  text, and the exact diff that follows shows the numbers anyway.
* Signature: 128 universal hash functions h_i(x) = (a_i * x + b_i) mod p with p = 2^61 - 1,
  applied to a 64-bit blake2b fingerprint of each shingle; component i is the minimum
  of h_i over the set. Pr[component equal] = Jaccard (min-wise independence).
* LSH: 32 bands x 4 rows. Two sets collide in some band with probability
  1 - (1 - J^4)^32, i.e. 0.87 at J = 0.5, 0.99 at J = 0.6 and ~1 above 0.7, so every
  pair the policies could accept is retrieved while unrelated pairs rarely are.
"""

import hashlib
import re

import numpy as np

NUM_PERM = 128
BANDS, ROWS = 32, 4
PRIME = (1 << 61) - 1
SEED = 580

_rng = np.random.default_rng(SEED)
# a, b < 2^31 and x < 2^61 - 1 keep a * x below 2^92, so the products are done in
# Python ints via object arrays; 128 hash functions on ~1000 shingles is still ~1 ms.
_A = [int(v) for v in _rng.integers(1, 1 << 31, NUM_PERM)]
_B = [int(v) for v in _rng.integers(0, 1 << 31, NUM_PERM)]
_A_ARR = np.array(_A, dtype=object).reshape(-1, 1)
_B_ARR = np.array(_B, dtype=object).reshape(-1, 1)

_TOKEN = re.compile(r"[a-z0-9]+")
_HEXISH = re.compile(r"^[0-9a-f]+$")
_DIGITS = re.compile(r"\d+")


def tokens(text, mask_numbers=False):
    toks = _TOKEN.findall(str(text).lower())
    if mask_numbers:
        toks = ["0" if _HEXISH.match(t) and any(c.isdigit() for c in t) else _DIGITS.sub("0", t)
                for t in toks]
    return toks


def shingles(text, k=3, mask_numbers=False):
    toks = tokens(text, mask_numbers)
    if len(toks) < k:                       # a very short text is one shingle, not none
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def _fingerprint(shingle):
    return int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big") % PRIME


def signature(shingle_set):
    """128 minimum hash values; an empty set gets an all-max signature (matches nothing but itself)."""
    if not shingle_set:
        return np.full(NUM_PERM, PRIME, dtype=np.int64)
    x = np.array([_fingerprint(s) for s in sorted(shingle_set)], dtype=object).reshape(1, -1)
    hashed = (_A_ARR * x + _B_ARR) % PRIME              # NUM_PERM x |set|
    return np.array(hashed.min(axis=1), dtype=np.int64)


def estimate(sig_a, sig_b):
    """Fraction of equal components: the MinHash estimate of Jaccard similarity."""
    return float(np.mean(sig_a == sig_b))


def jaccard(a, b):
    """Exact Jaccard of two shingle sets (used only to measure the estimator's error)."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class LSHIndex:
    """Banded LSH over MinHash signatures: add(key, sig), query(sig) -> [(key, est_jaccard)]."""

    def __init__(self, bands=BANDS, rows=ROWS):
        assert bands * rows == NUM_PERM
        self.bands, self.rows = bands, rows
        self.buckets = [dict() for _ in range(bands)]
        self.sigs = {}

    def _band_keys(self, sig):
        for b in range(self.bands):
            yield b, sig[b * self.rows:(b + 1) * self.rows].tobytes()

    def add(self, key, sig):
        self.sigs[key] = sig
        for b, band in self._band_keys(sig):
            self.buckets[b].setdefault(band, []).append(key)

    def candidates(self, sig):
        found = set()
        for b, band in self._band_keys(sig):
            found.update(self.buckets[b].get(band, ()))
        return found

    def query(self, sig, min_sim=0.0):
        """Candidates from colliding buckets, re-scored on the full signature, best first."""
        scored = [(key, estimate(sig, self.sigs[key])) for key in self.candidates(sig)]
        return sorted((s for s in scored if s[1] >= min_sim), key=lambda s: (-s[1], str(s[0])))

    def __len__(self):
        return len(self.sigs)
