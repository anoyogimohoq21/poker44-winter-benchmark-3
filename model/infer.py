"""Self-contained serving inference for poker44-knight-3 (KnightGateC).

Loads the trained knightgate artifact, extracts the single tree feature view
(identical code path to training), and averages the members with the smooth
logistic anchor promoted to 0.26 (monotone LightGBM 0.40, monotone
HistGradientBoosting 0.34) — the most human-protective vote of the family.
The decision boundary is moved onto 0.5 with a curved two-sided power remap
(gamma 0.85 above the threshold, 1.10 below), which is strictly monotone but
eases positives away from the boundary while pressing uncertain negatives
further from it. A per-batch positive-fraction cap then bounds flagged
chunks. Ranking — and therefore AP / recall@FPR — is never altered post-hoc.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from typing import Any, Dict, List

import numpy as np

from hg_features import tree_view
from hg_model import KnightGateC  # noqa: F401  (required to unpickle the artifact)

_ART_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
_ARTIFACT = os.environ.get("POKER44_ARTIFACT", "knightgate_c_v2.pkl")
_MAX_POS_FRAC = float(os.environ.get("POKER44_MAX_POS_FRAC", "0.22"))
_MAX_EVAL_HANDS = int(os.environ.get("POKER44_MAX_HANDS_PER_CHUNK_EVAL", "128"))
_GAMMA_POS = float(os.environ.get("POKER44_BOUNDARY_GAMMA_POS", "0.85"))
_GAMMA_NEG = float(os.environ.get("POKER44_BOUNDARY_GAMMA_NEG", "1.10"))
_EMPTY_CHUNK_SCORE = float(os.environ.get("POKER44_EMPTY_CHUNK_SCORE", "0.12"))


def _bounded_subsample(chunk: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Evenly-spaced, order-preserving subsample of oversized chunks.

    Live validator chunks can far exceed benchmark sizes; per-hand normalized
    features make an evenly-spaced subsample distribution-safe, and the cap
    bounds feature-extraction latency. Chunks at or under the limit pass
    through unchanged.
    """
    limit = _MAX_EVAL_HANDS
    if limit <= 0 or len(chunk) <= limit:
        return chunk
    if limit == 1:
        return [chunk[len(chunk) // 2]]

    last_index = len(chunk) - 1
    slots = limit - 1
    indices = {
        min(last_index, round(index * last_index / slots))
        for index in range(limit)
    }
    return [chunk[index] for index in sorted(indices)]


def artifact_path() -> str:
    return os.path.join(_ART_DIR, _ARTIFACT)


def artifact_sha256() -> str:
    digest = hashlib.sha256()
    with open(artifact_path(), "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _cap_positive_fraction(scores: np.ndarray, max_frac: float) -> np.ndarray:
    """Cap the fraction of >=0.5 calls per batch WITHOUT changing the ranking.

    Weakest overflow positives are re-seated in a thin band immediately below
    0.5 but strictly above every existing negative; global ordering (AP,
    recall@FPR) is preserved exactly.
    """
    s = np.asarray(scores, dtype=float)
    n = s.size
    if n == 0 or max_frac >= 1.0:
        return s
    k = max(1, int(np.floor(max_frac * n)))
    positive = np.flatnonzero(s >= 0.5)
    if positive.size <= k:
        return s
    order = positive[np.argsort(-s[positive], kind="stable")]
    squeeze = order[k:]
    below = s[s < 0.5]
    lo = min(float(below.max()) if below.size else 0.46, 0.4985)
    span = 0.5 - lo
    out = s.copy()
    m = squeeze.size
    for rank, idx in enumerate(squeeze):
        out[idx] = lo + span * (m - rank) / (m + 1.5)
    return np.clip(out, 0.0, 1.0)


def _curved_boundary(
    p: np.ndarray,
    t: float,
    gamma_pos: float = _GAMMA_POS,
    gamma_neg: float = _GAMMA_NEG,
) -> np.ndarray:
    """Two-sided monotone power remap moving decision threshold t onto 0.5.

    Above t, scores follow 0.5 + 0.5 * x**gamma_pos (gamma_pos < 1 lifts
    positives clear of the boundary); below t, 0.5 * x**gamma_neg
    (gamma_neg > 1 presses uncertain negatives down, protecting humans).
    Both branches are strictly increasing, so ranking is preserved exactly.
    """
    t = float(min(max(t, 1e-6), 1 - 1e-6))
    p = np.asarray(p, dtype=float)
    pos = 0.5 + 0.5 * np.power(np.clip((p - t) / (1.0 - t), 0.0, 1.0), gamma_pos)
    neg = 0.5 * np.power(np.clip(p / t, 0.0, 1.0), gamma_neg)
    return np.clip(np.where(p >= t, pos, neg), 0.0, 1.0)


def _rows(chunks, view_fn, cols) -> np.ndarray:
    feats = [view_fn(c) for c in chunks]
    return np.array([[float(d.get(c, 0.0)) for c in cols] for d in feats], dtype=float)


class ServingModel:
    def __init__(self, art_dir: str = _ART_DIR):
        with open(os.path.join(art_dir, _ARTIFACT), "rb") as fh:
            self.ens = pickle.load(fh)
        with open(os.path.join(art_dir, "meta.json")) as fh:
            self.meta = json.load(fh)
        self.threshold: float = float(self.meta["deploy_threshold"])
        self.artifact_name: str = _ARTIFACT

    def score_chunks(self, chunks: List[List[Dict[str, Any]]]) -> List[float]:
        if not chunks:
            return []
        compressed = [_bounded_subsample(list(chunk or [])) for chunk in chunks]
        p = self.ens.score(_rows(compressed, tree_view, self.ens.cols))
        scores = _curved_boundary(np.asarray(p, dtype=float), self.threshold)
        scores = _cap_positive_fraction(scores, _MAX_POS_FRAC)
        # Empty-chunk fallback is keyed on the ORIGINAL chunk, not the
        # compressed one.
        return [_EMPTY_CHUNK_SCORE if not chunk else round(float(s), 6)
                for chunk, s in zip(chunks, scores)]


_SINGLETON: ServingModel | None = None


def get_model() -> ServingModel:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = ServingModel()
    return _SINGLETON
