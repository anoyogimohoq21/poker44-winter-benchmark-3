"""Poker44 miner — Cinder Fisher-discriminant bot detector.

Cinder scores each received chunk (one player, ~30 hands) by whitening a
regularity-tilted feature space and projecting onto a shrinkage Fisher
discriminant axis that separates human from scripted-play centroids. Its
distance-based decision rule fails differently from the linear and tree
detectors, which makes it a genuinely independent model on the subnet.

Only miner-visible action/geometry signal is read (hole cards, board and
outcome are neutralized on the live payload). Served logic lives in
``neurons/cinder_engine.py`` and the committed axis in
``neurons/cinder_params.py``; both are hashed into the manifest.
"""

import time
from pathlib import Path
from typing import Tuple

import bittensor as bt

from poker44.base.miner import BaseMinerNeuron
from poker44.utils.model_manifest import (
    build_local_model_manifest,
    evaluate_manifest_compliance,
    manifest_digest,
)
from poker44.validator.synapse import DetectionSynapse

from neurons import cinder_engine

MODEL_ARTIFACT = Path(__file__).resolve().parents[1] / "model" / "cinder_params.json"
MODEL_REFRESH_SECONDS = 900


def build_miner_manifest(model_version: str = "baseline") -> dict:
    """Construct the Cinder model manifest (env fills repo/commit/name)."""
    repo_root = Path(__file__).resolve().parents[1]
    implementation_files = [
        (repo_root / "neurons" / "miner.py").resolve(),
        (repo_root / "neurons" / "cinder_engine.py").resolve(),
        (repo_root / "neurons" / "cinder_params.py").resolve(),
    ]
    manifest = build_local_model_manifest(
        repo_root=repo_root,
        implementation_files=implementation_files,
        defaults={
            "model_name": "poker44-winter-cinder",
            "model_version": f"cinder-1.4+{model_version}",
            "framework": "fisher-lda-discriminant",
            "license": "MIT",
            "open_source": True,
            "inference_mode": "remote",
            "notes": (
                "Cinder: shrinkage Fisher linear discriminant over a regularity-tilted "
                "feature space (bet-sizing dispersion, cross-hand aggression variance). "
                "Whitened-centroid detector robust to live-payload canonicalization."
            ),
            "training_data_statement": (
                "Discriminant axis estimated on the public Poker44 daily training "
                "benchmark (api.poker44.net/api/v1/benchmark) across multiple release "
                "dates; features are miner-visible regularity/behavioral statistics."
            ),
            "training_data_sources": ["poker44-public-benchmark"],
            "private_data_attestation": (
                "No validator-only evaluation data is used; only the public labeled "
                "benchmark is consumed and the live evaluation stream is never stored."
            ),
        },
    )
    manifest["data_attestation"] = (
        "Discriminant axis is reproducible from the public benchmark; committed "
        "baseline in neurons/cinder_params.py matches served logic."
    )
    manifest["detector_family"] = "cinder-fisher-discriminant"
    manifest["feature_count"] = len(cinder_engine.FEATURE_ORDER)
    return manifest


class Miner(BaseMinerNeuron):
    """Cinder miner: calibrated Fisher-discriminant chunk scorer."""

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        bt.logging.info("🔥 Cinder Poker44 miner started (Fisher-discriminant detector)")

        self.model = cinder_engine.build_model()
        self._model_loaded_at = time.time()
        self._artifact_mtime = self._current_artifact_mtime()

        self.model_manifest = build_miner_manifest(self.model.version)
        self.manifest_compliance = evaluate_manifest_compliance(self.model_manifest)
        self.manifest_digest = manifest_digest(self.model_manifest)
        self._log_manifest_startup()
        bt.logging.info(f"Axon created: {self.axon}")

    def _current_artifact_mtime(self) -> float:
        try:
            return MODEL_ARTIFACT.stat().st_mtime
        except OSError:
            return 0.0

    def _maybe_refresh_model(self) -> None:
        if time.time() - self._model_loaded_at < MODEL_REFRESH_SECONDS:
            return
        self._model_loaded_at = time.time()
        mtime = self._current_artifact_mtime()
        if mtime == self._artifact_mtime:
            return
        try:
            self.model = cinder_engine.build_model()
            self._artifact_mtime = mtime
            self.model_manifest["model_version"] = f"cinder-1.4+{self.model.version}"
            self.manifest_digest = manifest_digest(self.model_manifest)
            bt.logging.info(f"Cinder model refreshed to version {self.model.version}")
        except Exception as exc:
            bt.logging.warning(f"Cinder model refresh failed, keeping current: {exc}")

    def _log_manifest_startup(self) -> None:
        bt.logging.info(
            "Cinder manifest | "
            f"status={self.manifest_compliance['status']} "
            f"missing={self.manifest_compliance['missing_fields']} "
            f"model={self.model_manifest.get('model_name')} "
            f"version={self.model_manifest.get('model_version')} "
            f"repo={self.model_manifest.get('repo_url')} "
            f"commit={self.model_manifest.get('repo_commit')} "
            f"digest={self.manifest_digest[:12]}"
        )

    async def forward(self, synapse: DetectionSynapse) -> DetectionSynapse:
        self._maybe_refresh_model()
        chunks = synapse.chunks or []
        scores = [self.model.score_chunk(chunk) for chunk in chunks]
        synapse.risk_scores = scores
        synapse.predictions = [s >= 0.5 for s in scores]
        synapse.model_manifest = dict(self.model_manifest)
        bt.logging.info(
            f"Cinder scored {len(chunks)} chunks | "
            f"flagged={sum(1 for s in scores if s >= 0.5)}"
        )
        return synapse

    async def blacklist(self, synapse: DetectionSynapse) -> Tuple[bool, str]:
        return self.common_blacklist(synapse)

    async def priority(self, synapse: DetectionSynapse) -> float:
        return self.caller_priority(synapse)


if __name__ == "__main__":
    with Miner() as miner:
        bt.logging.info("Cinder miner running...")
        while True:
            bt.logging.info(
                f"Miner UID: {miner.uid} | Incentive: {miner.metagraph.I[miner.uid]}"
            )
            time.sleep(5 * 60)
