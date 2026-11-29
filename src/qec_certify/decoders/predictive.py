"""Prediction-driven routing to a fallback decoder for structurally hard syndromes."""

from __future__ import annotations

import numpy as np

from qec_certify.decoders.base import Decoder
from qec_certify.decoders.relay import RelayBPDecoder
from qec_certify.eval.hardness import FEATURE_NAMES, shot_hardness_features
from qec_certify.eval.hardness_model import HardnessLogisticModel


class PredictiveFallbackDecoder(Decoder):
    """Route shots predicted to be hard before running the primary decoder."""

    def __init__(
        self,
        primary: RelayBPDecoder,
        fallback: Decoder,
        model: HardnessLogisticModel,
        *,
        fallback_on_primary_failure: bool = False,
    ) -> None:
        if primary.num_detectors != fallback.num_detectors:
            raise ValueError("primary and fallback detector counts differ")
        if primary.num_observables != fallback.num_observables:
            raise ValueError("primary and fallback observable counts differ")
        self.primary = primary
        self.fallback = fallback
        self.model = model
        self.fallback_on_primary_failure = fallback_on_primary_failure
        self.num_detectors = primary.num_detectors
        self.num_observables = primary.num_observables

    def predict(self, detection_events: np.ndarray) -> np.ndarray:
        dets = self._check_detection_events(detection_events)
        features = shot_hardness_features(self.primary.dem, dets)
        indices = [FEATURE_NAMES.index(name) for name in self.model.feature_names]
        features = features[:, indices]
        self.last_predicted_hard_probability = self.model.predict_proba(features)
        self.last_preemptive_fallback = self.model.predict_hard(features)
        self.last_primary_attempted = ~self.last_preemptive_fallback

        predictions = np.empty((len(dets), self.num_observables), dtype=bool)
        self.last_primary_success = np.zeros(len(dets), dtype=bool)
        self.last_decode_iterations = np.zeros(len(dets), dtype=np.int64)
        if self.last_primary_attempted.any():
            predictions[self.last_primary_attempted] = self.primary.predict(
                dets[self.last_primary_attempted]
            )
            self.last_primary_success[self.last_primary_attempted] = (
                self.primary.last_decode_success
            )
            self.last_decode_iterations[self.last_primary_attempted] = (
                self.primary.last_decode_iterations
            )

        routed = self.last_preemptive_fallback.copy()
        if self.fallback_on_primary_failure:
            routed |= self.last_primary_attempted & ~self.last_primary_success
        self.last_fallback = routed
        self.last_fallback_success = np.zeros(len(dets), dtype=bool)
        if routed.any():
            predictions[routed] = self.fallback.predict(dets[routed])
            if isinstance(self.fallback, RelayBPDecoder):
                self.last_fallback_success[routed] = self.fallback.last_decode_success
            else:
                self.last_fallback_success[routed] = True
        self.last_final_success = np.where(
            routed, self.last_fallback_success, self.last_primary_success
        )
        return predictions
