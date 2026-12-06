# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2024-2026 Thomas Phil — runeflow
# See LICENSE and COMMERCIAL-LICENSE.md for licensing details.

"""NED supply-side feature group — measured production by fuel + CO₂.

Derives supply-side signals from NED's electricity production datasets
(see ``NedAdapter.download_production``).  These complement the weather-based
renewable proxies and the ENTSO-E generation forecasts with measured, TSO-quality
fuel-mix data.  Marginal price is driven by the residual demand and the
conventional (fossil) fleet, so fossil output and CO₂ intensity are the most
informative signals here.

Gated behind ``RUNEFLOW_ENABLE_NED_SUPPLY`` (off by default).
"""

from __future__ import annotations

import pandas as pd

from runeflow.zones.config import ZoneConfig

from .base import FeatureGroup
from .flags import feature_flag_enabled

# Production columns produced by NedAdapter.download_production / _forecast.
_TOTAL = "ned_prod_total_mw"
_GAS = "ned_prod_gas_mw"
_COAL = "ned_prod_coal_mw"
_NUCLEAR = "ned_prod_nuclear_mw"
_WIND_ON = "ned_prod_wind_onshore_mw"
_WIND_OFF = "ned_prod_wind_offshore_mw"
_SOLAR = "ned_prod_solar_mw"
_EMISSION = "ned_emission_total_kg"


def _sum(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(float("nan"), index=df.index)
    return df[present].sum(axis=1, min_count=1)


class NedSupplyFeatures(FeatureGroup):
    """Derived supply-side features from NED production-by-fuel data."""

    name = "ned_supply"

    def transform(self, df: pd.DataFrame, zone_cfg: ZoneConfig) -> pd.DataFrame:
        if not feature_flag_enabled("RUNEFLOW_ENABLE_NED_SUPPLY"):
            return df
        if _TOTAL not in df.columns:
            return df
        df = self._copy(df)

        total = df[_TOTAL]
        fossil = _sum(df, [_GAS, _COAL])
        renewable = _sum(df, [_WIND_ON, _WIND_OFF, _SOLAR])
        wind_total = _sum(df, [_WIND_ON, _WIND_OFF])

        df["ned_fossil_mw"] = fossil
        df["ned_renewable_mw"] = renewable
        df["ned_wind_total_mw"] = wind_total

        # Shares of total production (clipped to a sane range).
        safe_total = total.clip(lower=1.0)
        df["ned_fossil_share"] = (fossil / safe_total).clip(0, 1)
        df["ned_renewable_share"] = (renewable / safe_total).clip(0, 1)

        # CO₂ intensity: kg CO₂ / MWh == g CO₂ / kWh (emission is per-hour kg).
        if _EMISSION in df.columns:
            df["ned_co2_intensity_gkwh"] = df[_EMISSION] / safe_total

        # Net import: measured load minus measured production (negative = export).
        net_import = None
        if "ned_utilization_kwh" in df.columns:
            load_mw = df["ned_utilization_kwh"] / 1000.0
            net_import = load_mw - total
            df["ned_net_import_mw"] = net_import

        # Same-hour day-over-day deltas for the marginal-fossil signal.
        if _GAS in df.columns:
            df["ned_gas_change_24h"] = df[_GAS] - df[_GAS].shift(24)
        df["ned_fossil_change_24h"] = fossil - fossil.shift(24)
        if net_import is not None:
            df["ned_net_import_change_24h"] = net_import - net_import.shift(24)

        return df
