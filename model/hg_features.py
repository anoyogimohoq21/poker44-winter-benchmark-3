"""Feature view for poker44-knight-3 / knightgate-c (published; train == serve exactly).

tree_view: per-chunk behavioral aggregates + bucket/entropy fingerprints from
           the base library, plus chunk-size descriptors (raw and log) and two
           bounded safety ratios (aggression-vs-passive balance and fold-vs-call
           balance) that are sign-stable across dates and feed the monotone
           members cleanly. All three members consume this single view.
"""
import math

from poker44_ml.features import chunk_features


def tree_view(chunk):
    hands = chunk or []
    d = chunk_features(hands)
    n = float(len(hands))
    d["hand_count"] = n
    d["hand_count_log"] = math.log1p(n)
    aggr = float(d.get("schema_aggression_share_mean", 0.0))
    passive = float(d.get("schema_passive_share_mean", 0.0))
    fold = float(d.get("schema_fold_share_mean", 0.0))
    call = float(d.get("schema_call_share_mean", 0.0))
    d["safety_aggr_balance"] = aggr / (aggr + passive) if (aggr + passive) > 0 else 0.0
    d["safety_fold_balance"] = fold / (fold + call) if (fold + call) > 0 else 0.0
    return d
