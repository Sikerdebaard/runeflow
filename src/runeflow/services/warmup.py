# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2024-2026 Thomas Phil — runeflow
# See LICENSE and COMMERCIAL-LICENSE.md for licensing details.

"""
WarmupService — builds and caches the feature warmup window needed for
autoregressive inference.
"""

from __future__ import annotations

import logging

import inject
import pandas as pd

from runeflow.features import INFERENCE_WARMUP_DAYS
from runeflow.features.flags import feature_flag_enabled
from runeflow.ports.store import DataStore
from runeflow.zones.config import ZoneConfig

logger = logging.getLogger(__name__)

TARGET_COLUMN = "Price_EUR_MWh"


class WarmupService:
    """
    Assembles the most recent INFERENCE_WARMUP_DAYS × 24 hours of
    raw (un-engineered) data and persists it to the store.

    The inference loop prepends this window to each forecast step so that
    all rolling-window features have sufficient history.
    """

    @inject.autoparams()
    def __init__(
        self,
        zone_cfg: ZoneConfig = inject.attr("zone_config"),  # type: ignore[assignment]  # noqa: B008
        store: DataStore = inject.attr(DataStore),  # type: ignore[assignment]  # noqa: B008
    ) -> None:
        self._zone_cfg = zone_cfg
        self._store = store

    # ------------------------------------------------------------------
    def run(self, force: bool = False) -> pd.DataFrame:
        zone = self._zone_cfg.zone

        if not force:
            cached = self._store.load_warmup_cache(zone)
            if cached is not None and not cached.empty:
                logger.info("Warmup cache already exists (%d rows), skipping", len(cached))
                return cached

        logger.info("Building warmup cache for zone=%s", zone)

        price_series = self._store.load_prices(zone)
        weather_series = self._store.load_weather(zone)
        if price_series is None or weather_series is None:
            raise RuntimeError(f"Missing data for zone={zone}. Run 'update-data' first.")

        df_prices = price_series.to_dataframe()
        idx = pd.DatetimeIndex(df_prices.index)
        df_prices.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        df_prices = df_prices[["Price_EUR_MWh"]]

        df_weather = weather_series.df.astype("float64")
        idx = pd.DatetimeIndex(df_weather.index)
        df_weather.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")

        df = df_weather.join(df_prices, how="left")

        supp = self._store.load_supplemental(zone, "historical")
        if supp is not None and not supp.empty:
            idx = pd.DatetimeIndex(supp.index)
            supp.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
            df = df.join(supp, how="left")

        commodity = self._store.load_supplemental(zone, "commodity")
        if commodity is not None and not commodity.empty:
            idx = pd.DatetimeIndex(commodity.index)
            commodity.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
            new_cols = [c for c in commodity.columns if c not in df.columns]
            if new_cols:
                df = df.join(commodity[new_cols], how="left")

        if feature_flag_enabled("RUNEFLOW_ENABLE_TSO_GENERATION"):
            gen = self._store.load_generation(zone)
            if gen is not None and not gen.df.empty:
                gen_df = gen.df.astype("float64")
                gen_idx = pd.DatetimeIndex(gen_df.index)
                gen_df.index = (
                    gen_idx.tz_localize("UTC") if gen_idx.tz is None else gen_idx.tz_convert("UTC")
                )
                # ENTSO-E returns 15-min generation; align to the hourly frame.
                gen_df = gen_df.resample("1h").mean()
                new_cols = [c for c in gen_df.columns if c not in df.columns]
                if new_cols:
                    df = df.join(gen_df[new_cols], how="left")

        if feature_flag_enabled("RUNEFLOW_ENABLE_NED_SUPPLY"):
            prod = self._store.load_supplemental(zone, "production_hist")
            if prod is not None and not prod.empty:
                prod_idx = pd.DatetimeIndex(prod.index)
                prod.index = (
                    prod_idx.tz_localize("UTC")
                    if prod_idx.tz is None
                    else prod_idx.tz_convert("UTC")
                )
                new_cols = [c for c in prod.columns if c not in df.columns]
                if new_cols:
                    df = df.join(prod[new_cols], how="left")

        if feature_flag_enabled("RUNEFLOW_ENABLE_FLOWS"):
            flows = self._store.load_supplemental(zone, "flows_hist")
            if flows is not None and not flows.empty:
                flows_idx = pd.DatetimeIndex(flows.index)
                flows.index = (
                    flows_idx.tz_localize("UTC")
                    if flows_idx.tz is None
                    else flows_idx.tz_convert("UTC")
                )
                new_cols = [c for c in flows.columns if c not in df.columns]
                if new_cols:
                    df = df.join(flows[new_cols], how="left")

        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="first")]

        # Keep only the most recent warmup window
        n_rows = INFERENCE_WARMUP_DAYS * 24
        df = df.tail(n_rows)

        self._store.save_warmup_cache(df, zone)
        logger.info("Warmup cache saved (%d rows)", len(df))
        return df
