# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2024-2026 Thomas Phil — runeflow
# See LICENSE and COMMERCIAL-LICENSE.md for licensing details.

"""Spike-classifier model — binary XGBoost for "is this a price-spike hour?".

Trained on a binarised target (price in the top ``SPIKE_PERCENTILE`` % of the
training window) and used at inference to *soft-gate* the extreme-high model:
``prediction = P50 * (1 - p_spike) + extreme_high * p_spike``.  A learned
classifier gates far better than the previous fixed time-of-day conditions
(evening peak / solar cliff), which is what measurably improves tail accuracy.
"""

from __future__ import annotations

import logging
import pickle
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from runeflow.exceptions import ModelNotTrainedError
from runeflow.ports.model import ModelPort
from runeflow.ports.store import DataStore

logger = logging.getLogger(__name__)


class SpikeClassifierModel(ModelPort):
    """Binary classifier for extreme price-spike hours."""

    name = "spike_classifier"

    SPIKE_PERCENTILE = 95.0

    PARAMS: dict[str, Any] = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "scale_pos_weight": 20.0,
    }

    def __init__(self) -> None:
        self._model: xgb.XGBClassifier | None = None
        self._trained = False
        self._threshold = 0.0
        self._metrics: dict[str, Any] = {}

    @property
    def is_trained(self) -> bool:
        return self._trained

    @property
    def threshold(self) -> float:
        """Price threshold (EUR/MWh) above which a sample is a spike."""
        return self._threshold

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        sample_weight: pd.Series | None = None,
    ) -> dict[str, Any]:
        self._threshold = float(np.percentile(y_train.to_numpy(), self.SPIKE_PERCENTILE))
        y_bin = (y_train.to_numpy() >= self._threshold).astype(int)

        self._model = xgb.XGBClassifier(random_state=42, **self.PARAMS)
        if X_val is not None and y_val is not None and len(X_val) > 0:
            yv_bin = (y_val.to_numpy() >= self._threshold).astype(int)
            self._model.fit(X_train, y_bin, eval_set=[(X_val, yv_bin)], verbose=False)
        else:
            self._model.fit(X_train, y_bin, verbose=False)

        self._trained = True
        self._metrics = {"spike_threshold": self._threshold}
        logger.info("  SpikeClassifier trained (threshold=%.1f EUR/MWh)", self._threshold)
        return self._metrics

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._trained or self._model is None:
            raise ModelNotTrainedError("SpikeClassifierModel not trained")
        proba = self._model.predict_proba(X)[:, 1]
        return pd.DataFrame({"spike_probability": proba}, index=X.index)

    def save(self, store: DataStore, zone: str) -> None:
        store.save_model(
            pickle.dumps({"model": self._model, "threshold": self._threshold}),
            zone,
            self.name,
        )

    def load(self, store: DataStore, zone: str) -> bool:
        raw = store.load_model(zone, self.name)
        if raw is None:
            return False
        try:
            payload = pickle.loads(raw)
            self._model = payload["model"]
            self._threshold = float(payload.get("threshold", 0.0))
            self._trained = True
            return True
        except Exception:
            logger.exception("Failed to load %s", self.name)
            return False
