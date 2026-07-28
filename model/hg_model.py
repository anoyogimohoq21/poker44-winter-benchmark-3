"""poker44-knight-3 — KnightGateC: anchor-weighted monotone soft-vote detector.

Family: human-safety-first probability ensemble (knightgate lineage). Three
members average class-1 probabilities with the smooth anchor promoted:
  * a 3-seed monotone-constrained LightGBM (sign-stable features only, 0.40);
  * a monotone-constrained HistGradientBoosting (0.34);
  * a standardized L2 logistic regression anchor raised to 0.26 — the smooth,
    low-variance member gets a genuine seat at the table, damping tree
    overconfidence near the decision boundary.
Two of the three members carry per-feature monotone constraints derived from
sign-stable cross-date Spearman correlations, so the risk score can only move
in the agreed direction as a feature grows. The heavier anchor is the most
human-protective configuration of the family under distribution shift.
"""
import numpy as np


class KnightGateC:
    def __init__(self, mono, histgb, logit, cols, weights=(0.40, 0.34, 0.26)):
        self.mono = mono
        self.histgb = histgb
        self.logit = logit
        self.cols = list(cols)
        self.weights = tuple(float(w) for w in weights)

    def score(self, X):
        stacked = np.column_stack([
            self.mono.predict_proba(X)[:, 1],
            self.histgb.predict_proba(X)[:, 1],
            self.logit.predict_proba(X)[:, 1],
        ])
        w = np.asarray(self.weights, dtype=float)
        return stacked.dot(w) / float(w.sum())
