"""Hybrid residual MLP decoder correcting a base decoder's logical predictions."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from qec_certify.decoders.base import Decoder
from qec_certify.decoders.mwpm import MWPMDecoder
from qec_certify.decoders.nn.mlp import MAX_OBSERVABLES, _num_threads
from qec_certify.sim import SyndromeData
from qec_certify.utils.bits import pack_bits, unpack_bits


@dataclass(frozen=True)
class ResidualMLPConfig:
    """Architecture and optimisation settings for :class:`ResidualMLPDecoder`."""

    hidden_sizes: tuple[int, ...] = (128, 64)
    epochs: int = 25
    min_steps: int = 0
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    include_matched_edges: bool = True
    seed: int = 0
    num_threads: int = 1


class ResidualMLPDecoder(Decoder):
    """Predict residual logical flips ``base(s) XOR l`` from syndromes and matching features.

    Initialised so that an unfitted model predicts residual class ``0`` (matching ``base``
    identically), and calibrated by validation loss including the epoch-0 prior baseline so
    training only overrides ``base`` when validation cross-entropy improves.
    """

    def __init__(self, base: Decoder, config: ResidualMLPConfig | None = None) -> None:
        if not 1 <= base.num_observables <= MAX_OBSERVABLES:
            raise ValueError(
                f"num_observables must be in [1, {MAX_OBSERVABLES}], got {base.num_observables}"
            )
        self.base = base
        self.num_detectors = base.num_detectors
        self.num_observables = base.num_observables
        self.config = config or ResidualMLPConfig()
        self.history: list[dict[str, float | int | None]] = []
        self.last_override_rate = 0.0

        self._edge_index: dict[tuple[int, int], int] = {}
        if self.config.include_matched_edges and isinstance(base, MWPMDecoder):
            keys = {
                (int(u), -1) if v is None else (min(int(u), int(v)), max(int(u), int(v)))
                for u, v, _ in base.matching.edges()
            }
            self._edge_index = {key: idx for idx, key in enumerate(sorted(keys))}

        self.input_dim = self.num_detectors + len(self._edge_index) + self.num_observables
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            self.model = self._build_model()
        self._init_output_prior([1.0] + [math.exp(-6.0)] * ((2**self.num_observables) - 1))

    @property
    def parameter_count(self) -> int:
        return sum(param.numel() for param in self.model.parameters())

    def _build_model(self) -> nn.Sequential:
        layers: list[nn.Module] = []
        width = self.input_dim
        for hidden in self.config.hidden_sizes:
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        layers.append(nn.Linear(width, 2**self.num_observables))
        return nn.Sequential(*layers)

    def _init_output_prior(self, class_frequencies: list[float]) -> None:
        out_layer = self.model[-1]
        assert isinstance(out_layer, nn.Linear)
        with torch.no_grad():
            out_layer.weight.zero_()
            base_freq = max(class_frequencies[0], 1e-4)
            biases = [0.0] + [
                math.log(max(freq, 1e-4) / base_freq) for freq in class_frequencies[1:]
            ]
            out_layer.bias.copy_(torch.tensor(biases, dtype=out_layer.bias.dtype))

    def _features_and_base(self, dets: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        base_pred = self.base.predict(dets)
        parts = [dets.astype(np.float32)]
        if self._edge_index:
            assert isinstance(self.base, MWPMDecoder)
            edge_feats = np.zeros((len(dets), len(self._edge_index)), dtype=np.float32)
            for row_idx, row in enumerate(dets):
                if not row.any():
                    continue
                edges = self.base.matching.decode_to_edges_array(
                    row, enable_correlations=self.base.correlated
                )
                for u, v in edges:
                    u_i, v_i = int(u), int(v)
                    key = (u_i, -1) if v_i == -1 else (min(u_i, v_i), max(u_i, v_i))
                    col = self._edge_index.get(key)
                    if col is not None:
                        edge_feats[row_idx, col] = 1.0
            parts.append(edge_feats)
        parts.append(base_pred.astype(np.float32))
        return torch.from_numpy(np.hstack(parts)), base_pred

    def fit(
        self, data: SyndromeData | None = None, val: SyndromeData | None = None
    ) -> ResidualMLPDecoder:
        """Train on residual errors ``data.observable_flips XOR base.predict(dets)``."""
        if data is None:
            raise ValueError("ResidualMLPDecoder.fit requires training data")
        if data.shots == 0:
            raise ValueError("training data has no shots")
        dets = self._check_detection_events(data.detection_events)
        if data.observable_flips.shape[1] != self.num_observables:
            raise ValueError(
                f"expected {self.num_observables} observables, got {data.observable_flips.shape[1]}"
            )
        features, base_pred = self._features_and_base(dets)
        residuals = pack_bits(data.observable_flips ^ base_pred)
        labels = torch.from_numpy(residuals)

        num_classes = 2**self.num_observables
        counts = np.bincount(residuals, minlength=num_classes).astype(np.float64)
        self._init_output_prior((counts / len(residuals)).tolist())

        val_tensors = None
        if val is not None:
            val_dets = self._check_detection_events(val.detection_events)
            val_feats, val_base = self._features_and_base(val_dets)
            val_labels = torch.from_numpy(pack_bits(val.observable_flips ^ val_base))
            val_tensors = (val_feats, val_labels)

        cfg = self.config
        steps_per_epoch = -(-len(features) // cfg.batch_size)
        epochs = max(cfg.epochs, -(-cfg.min_steps // steps_per_epoch))
        loss_fn = nn.CrossEntropyLoss()
        self.history = []

        with torch.random.fork_rng(devices=[]), _num_threads(cfg.num_threads):
            torch.manual_seed(cfg.seed + 1)
            best_state = copy.deepcopy(self.model.state_dict())
            best_val = self._loss(val_tensors, loss_fn) if val_tensors is not None else float("inf")
            if val_tensors is not None:
                self.history.append(
                    {
                        "epoch": 0,
                        "train_loss": self._loss((features, labels), loss_fn),
                        "val_loss": best_val,
                    }
                )
            optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
            for epoch in range(1, epochs + 1):
                self.model.train()
                order = torch.randperm(len(features))
                total = 0.0
                for start in range(0, len(order), cfg.batch_size):
                    idx = order[start : start + cfg.batch_size]
                    optimizer.zero_grad()
                    loss = loss_fn(self.model(features[idx]), labels[idx])
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(idx)
                val_loss = self._loss(val_tensors, loss_fn) if val_tensors is not None else None
                self.history.append(
                    {"epoch": epoch, "train_loss": total / len(features), "val_loss": val_loss}
                )
                if val_loss is not None and val_loss < best_val:
                    best_val = val_loss
                    best_state = copy.deepcopy(self.model.state_dict())
            if val_tensors is not None:
                self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict(self, detection_events: np.ndarray) -> np.ndarray:
        dets = self._check_detection_events(detection_events)
        features, base_pred = self._features_and_base(dets)
        self.model.eval()
        with torch.no_grad(), _num_threads(self.config.num_threads):
            logits = self.model(features)
            res_classes = torch.argmax(logits, dim=1).numpy()
        self.last_override_rate = float((res_classes != 0).mean()) if len(dets) else 0.0
        return base_pred ^ unpack_bits(res_classes, self.num_observables)

    def _loss(self, tensors: tuple[torch.Tensor, torch.Tensor], loss_fn: nn.Module) -> float:
        features, labels = tensors
        self.model.eval()
        with torch.no_grad():
            return loss_fn(self.model(features), labels).item()
