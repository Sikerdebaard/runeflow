# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2024-2026 Thomas Phil — runeflow
# See LICENSE and COMMERCIAL-LICENSE.md for licensing details.

"""Cross-border flow feature group (NED import/export).

Cross-border flows capture the European market-coupling signal that weather-based
neighbour proxies miss: when NL exports hard on weekdays it is typically because
neighbouring markets are tight and pulling NL prices up through the interconnectors.

Gated behind ``RUNEFLOW_ENABLE_FLOWS`` (off by default).
"""

from __future__ import annotations

import pandas as pd

from runeflow.zones.config import ZoneConfig

from .base import FeatureGroup
from .flags import feature_flag_enabled


class CrossBorderFlowFeatures(FeatureGroup):
    """Derived import/export features from NED cross-border flow data."""

    name = "cross_border_flows"

    def transform(self, df: pd.DataFrame, zone_cfg: ZoneConfig) -> pd.DataFrame:
        if not feature_flag_enabled("RUNEFLOW_ENABLE_FLOWS"):
            return df
        has_import = "ned_import_mw" in df.columns
        has_export = "ned_export_mw" in df.columns
        if not has_import and not has_export:
            return df
        df = self._copy(df)

        import_mw = df["ned_import_mw"] if has_import else pd.Series(0.0, index=df.index)
        export_mw = df["ned_export_mw"] if has_export else pd.Series(0.0, index=df.index)

        net_export = export_mw - import_mw  # > 0 == net exporter
        df["ned_net_export_mw"] = net_export
        df["ned_flow_volume_mw"] = export_mw + import_mw
        df["ned_export_share"] = (export_mw / (export_mw + import_mw + 1.0)).clip(0, 1)

        # Day-over-day change in net export (same-hour).
        df["ned_net_export_change_24h"] = net_export - net_export.shift(24)

        # Weekday / evening-peak interactions — the regime the user observed
        # (weekday exports coinciding with high prices).
        is_weekday = (df.index.dayofweek < 5).astype(float)  # type: ignore[attr-defined]
        is_peak = df.index.hour.isin([17, 18, 19, 20]).astype(float)  # type: ignore[attr-defined]
        df["ned_export_weekday_mw"] = export_mw * is_weekday
        df["ned_export_peak_mw"] = export_mw * is_peak
        df["ned_net_export_weekday_peak"] = net_export * is_weekday * is_peak

        return df
