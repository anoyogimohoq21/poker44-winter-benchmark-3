"""Cinder detector engine for Poker44.

Cinder is a generative / distance-style detector: a Fisher linear discriminant
with a shrinkage-regularized covariance. Instead of fitting a decision surface
directly (logistic) or partitioning space (trees), it whitens the feature space
and projects each chunk onto the axis that best separates the human and
scripted-play class centroids. That gives it a very different failure mode from
the other detectors, which is precisely why it is useful as an independent
model on the subnet.

Cinder tilts its feature vocabulary toward *regularity*: the coefficient of
variation and entropy of bet sizing, and the cross-hand dispersion of the hero's
aggression, because mechanical play is defined by how little it varies. As with
the sibling detectors, only miner-visible action/geometry signal is read — the
live payload strips hole cards, board and outcome.

Served logic: this module plus the committed discriminant axis in
``neurons/cinder_params.py``; ``model/cinder_params.json`` supersedes it when the
retrainer has produced a fresher axis.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

FEATURE_ORDER: List[str] = [
    # regularity / dispersion first — Cinder's emphasis
    "size_cv", "size_hhi", "size_top", "size_ent", "btp_cv", "btp_snap",
    "s_af", "s_raiser", "s_vpip", "s_pfr", "s_foldr", "s_checkr",
    "s_callr", "s_nact", "s_nha", "s_maxst",
    # behavioral centroid coordinates
    "m_vpip", "m_pfr", "m_af", "m_raiser", "m_callr", "m_checkr",
    "m_foldr", "m_postagg", "m_maxst", "m_nha",
]

_STREET_RANK = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
_LATE_STREETS = frozenset({"flop", "turn", "river"})
_AGGRESSIVE = frozenset({"bet", "raise"})
_POT_ANCHORS = (0.33, 0.5, 0.66, 0.75, 1.0, 1.5, 2.0)


def _flt(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _moments(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(max(0.0, var))


@dataclass
class _HandDescriptor:
    vpip: float
    pfr: float
    af: float
    raiser: float
    callr: float
    checkr: float
    foldr: float
    postagg: float
    maxst: float
    nact: float
    nha: float


def _describe_hand(hand: Dict) -> tuple[_HandDescriptor, List[float], List[float]]:
    meta = hand.get("metadata") or {}
    hero = int(_flt(meta.get("hero_seat"), 0))
    actions = hand.get("actions") or []
    mine = [a for a in actions if int(_flt(a.get("actor_seat"), -1)) == hero]

    reached = {a.get("street") for a in actions if a.get("street") in _STREET_RANK}
    depth = max((_STREET_RANK[s] for s in reached), default=0)

    types = [a.get("action_type") for a in mine]
    denom = max(1, len(types))
    raises, bets = types.count("raise"), types.count("bet")
    calls, checks, folds = types.count("call"), types.count("check"), types.count("fold")
    late = [a for a in mine if a.get("street") in _LATE_STREETS]
    late_aggr = sum(1 for a in late if a.get("action_type") in _AGGRESSIVE)

    sizes = [
        _flt(a.get("normalized_amount_bb"))
        for a in mine
        if a.get("action_type") in _AGGRESSIVE and _flt(a.get("normalized_amount_bb")) > 0
    ]
    ratios = [
        _flt(a.get("amount")) / _flt(a.get("pot_before"))
        for a in mine
        if a.get("action_type") in _AGGRESSIVE and _flt(a.get("pot_before")) > 0
    ]

    desc = _HandDescriptor(
        vpip=1.0 if (raises + bets + calls) > 0 else 0.0,
        pfr=1.0 if any(a.get("action_type") in _AGGRESSIVE and a.get("street") == "preflop"
                       for a in mine) else 0.0,
        af=(raises + bets) / max(1, calls + checks),
        raiser=raises / denom,
        callr=calls / denom,
        checkr=checks / denom,
        foldr=folds / denom,
        postagg=late_aggr / max(1, len(late)),
        maxst=float(depth),
        nact=float(len(actions)),
        nha=float(len(mine)),
    )
    return desc, sizes, ratios


def extract_features(chunk: Sequence[Dict]) -> Dict[str, float]:
    hands = list(chunk or [])
    if not hands:
        return {k: 0.0 for k in FEATURE_ORDER}

    descriptors: List[_HandDescriptor] = []
    sizes: List[float] = []
    ratios: List[float] = []
    for hand in hands:
        desc, sz, rt = _describe_hand(hand)
        descriptors.append(desc)
        sizes.extend(sz)
        ratios.extend(rt)

    feats: Dict[str, float] = {}
    for attr in ("vpip", "pfr", "af", "raiser", "callr", "checkr",
                 "foldr", "postagg", "maxst", "nact", "nha"):
        series = [getattr(d, attr) for d in descriptors]
        mean, std = _moments(series)
        feats["m_" + attr] = mean
        feats["s_" + attr] = std

    if len(sizes) >= 3:
        mean, std = _moments(sizes)
        feats["size_cv"] = std / (mean + 1e-9)
        counts: Dict[int, int] = {}
        for s in sizes:
            key = int(round(s))
            counts[key] = counts.get(key, 0) + 1
        total = sum(counts.values())
        probs = [c / total for c in counts.values()]
        feats["size_hhi"] = sum(p * p for p in probs)
        feats["size_top"] = max(probs)
        feats["size_ent"] = -sum(p * math.log(p + 1e-12) for p in probs)
    else:
        feats.update(size_cv=1.0, size_hhi=0.0, size_top=0.0, size_ent=3.0)

    if len(ratios) >= 3:
        mean, std = _moments(ratios)
        feats["btp_cv"] = std / (mean + 1e-9)
        feats["btp_snap"] = sum(
            1 for r in ratios if min(abs(a - r) for a in _POT_ANCHORS) < 0.06
        ) / len(ratios)
    else:
        feats.update(btp_cv=1.0, btp_snap=0.0)

    return {k: float(feats.get(k, 0.0)) for k in FEATURE_ORDER}


def _logistic(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


class CinderModel:
    """Shrinkage Fisher discriminant projection with a calibrated boundary."""

    def __init__(self, params: Dict):
        self.mu = list(params["mu"])
        self.sd = list(params["sd"])
        self.axis = list(params["axis"])
        self.theta = float(params.get("theta", 0.0))
        self.scale = float(params.get("scale", 1.0)) or 1.0
        self.slope = float(params.get("slope", 1.6))
        self.version = str(params.get("version", "baseline"))

    def _projection(self, feats: Dict[str, float]) -> float:
        total = 0.0
        for i, key in enumerate(FEATURE_ORDER):
            std = self.sd[i] if self.sd[i] else 1.0
            total += self.axis[i] * ((feats[key] - self.mu[i]) / std)
        return total

    def score_chunk(self, chunk: Sequence[Dict]) -> float:
        if not chunk:
            return 0.5
        proj = self._projection(extract_features(chunk))
        calibrated = _logistic(self.slope * (proj - self.theta) / self.scale)
        return round(min(1.0, max(0.0, calibrated)), 6)


from neurons.cinder_params import BASELINE_PARAMS  # noqa: E402


def _load_artifact_params() -> Dict | None:
    override = os.getenv("POKER44_CINDER_PARAMS_PATH", "").strip()
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.append(Path(__file__).resolve().parents[1] / "model" / "cinder_params.json")
    for path in candidates:
        try:
            if path.is_file():
                data = json.loads(path.read_text())
                if "axis" in data:
                    return data
        except Exception:
            continue
    return None


def build_model() -> CinderModel:
    return CinderModel(_load_artifact_params() or BASELINE_PARAMS)
