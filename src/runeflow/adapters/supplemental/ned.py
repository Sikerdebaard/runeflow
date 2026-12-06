# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2024-2026 Thomas Phil — runeflow
# See LICENSE and COMMERCIAL-LICENSE.md for licensing details.

"""NED (NL) supplemental data adapter — historical utilization + 9-day forecast."""

from __future__ import annotations

import datetime
import time
from datetime import datetime as dt
from datetime import timedelta

import pandas as pd
import requests
from loguru import logger

from runeflow.exceptions import AuthenticationError, DownloadError
from runeflow.ports.supplemental import SupplementalDataPort

_BASE_URL = "https://api.ned.nl/v1/utilizations"
_SUPPORTED_ZONES = {"NL"}

# Production (activity=Providing) electricity type IDs → short column label.
# These are the fuel/source breakdown used to build supply-side features.
_PRODUCTION_TYPES: dict[int, str] = {
    27: "total",  # ElectricityMix — total production + CO₂ emission
    18: "gas",  # FossilGasPower (marginal fuel)
    19: "coal",  # FossilHardCoal
    20: "nuclear",  # Nuclear (baseload)
    1: "wind_onshore",  # Wind op land
    51: "wind_offshore",  # Wind op zee (WindOffshoreC)
    2: "solar",  # Zonne-energie
}


class NedAdapter(SupplementalDataPort):
    """NED.nl historical electricity load + production, and 7-day forecasts."""

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise AuthenticationError("NED API key is required. Set the NED environment variable.")
        self._api_key = api_key
        self._headers = {"X-AUTH-TOKEN": api_key, "Accept": "application/ld+json"}

    def supports_zone(self, zone: str) -> bool:
        return zone.upper() in _SUPPORTED_ZONES

    # ── SupplementalDataPort interface ────────────────────────────────────────

    def download(self, zone: str, start: datetime.date, end: datetime.date) -> pd.DataFrame | None:
        if not self.supports_zone(zone):
            return None
        data = self._download_historical(start, end)
        if data is None or data.empty:
            return None
        # Rename volume → ned_utilization_kwh and set validfrom as index
        data["validfrom"] = pd.to_datetime(data["validfrom"])
        data = data.set_index("validfrom")
        if "volume" in data.columns:
            data = data[["volume"]].rename(columns={"volume": "ned_utilization_kwh"})
        return data

    def download_forecast(self, zone: str) -> pd.DataFrame | None:
        if not self.supports_zone(zone):
            return None
        data = self._download_forecasted()
        if data is None or data.empty:
            return None
        data["validfrom"] = pd.to_datetime(data["validfrom"])
        data = data.set_index("validfrom")
        if "forecast_kWh" in data.columns:
            data = data[["forecast_kWh"]].rename(columns={"forecast_kWh": "ned_forecast_kwh"})
        return data

    def download_production(
        self,
        zone: str,
        start: datetime.date,
        end: datetime.date,
    ) -> pd.DataFrame | None:
        """Download historical electricity production by fuel type (measured).

        Returns a wide DataFrame indexed by ``validfrom`` (UTC) with one
        ``ned_prod_<label>_mw`` column per fuel type plus ``ned_emission_<label>_kg``
        where the API reports CO₂.
        """
        if not self.supports_zone(zone):
            return None
        return self._download_types(_PRODUCTION_TYPES, classification=2, start=start, end=end)

    def download_production_forecast(self, zone: str) -> pd.DataFrame | None:
        """Download the 7-day electricity production forecast by fuel type."""
        if not self.supports_zone(zone):
            return None
        today = datetime.date.today()
        return self._download_types(
            _PRODUCTION_TYPES,
            classification=1,
            start=today,
            end=today + timedelta(days=7),
        )

    def download_flows(
        self,
        zone: str,
        start: datetime.date,
        end: datetime.date,
    ) -> pd.DataFrame | None:
        """Download historical cross-border flows (Import=3 / Export=4) in MW."""
        if not self.supports_zone(zone):
            return None
        import_mw = self._fetch_flow_series(3, classification=2, start=start, end=end)
        export_mw = self._fetch_flow_series(4, classification=2, start=start, end=end)
        columns: dict[str, pd.Series] = {}
        if import_mw is not None:
            columns["ned_import_mw"] = import_mw
        if export_mw is not None:
            columns["ned_export_mw"] = export_mw
        if not columns:
            return None
        df = pd.DataFrame(columns).sort_index()
        return df[~df.index.duplicated(keep="first")]

    def download_flows_forecast(self, zone: str) -> pd.DataFrame | None:
        """Download the (day-ahead) cross-border flow forecast in MW."""
        if not self.supports_zone(zone):
            return None
        today = datetime.date.today()
        import_mw = self._fetch_flow_series(
            3, classification=1, start=today, end=today + timedelta(days=7)
        )
        export_mw = self._fetch_flow_series(
            4, classification=1, start=today, end=today + timedelta(days=7)
        )
        columns: dict[str, pd.Series] = {}
        if import_mw is not None:
            columns["ned_import_mw"] = import_mw
        if export_mw is not None:
            columns["ned_export_mw"] = export_mw
        if not columns:
            return None
        df = pd.DataFrame(columns).sort_index()
        return df[~df.index.duplicated(keep="first")]

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _download_types(
        self,
        types: dict[int, str],
        *,
        classification: int,
        start: datetime.date,
        end: datetime.date,
    ) -> pd.DataFrame | None:
        """Fetch hourly production for several type IDs and align on ``validfrom``."""
        columns: dict[str, pd.Series] = {}
        for type_id, label in types.items():
            series = self._fetch_type_series(type_id, classification, start, end)
            if series is None:
                continue
            columns[f"ned_prod_{label}_mw"] = series["mw"]
            if "emission" in series:
                columns[f"ned_emission_{label}_kg"] = series["emission"]

        if not columns:
            return None
        df = pd.DataFrame(columns).sort_index()
        return df[~df.index.duplicated(keep="first")]

    def _fetch_type_series(
        self,
        type_id: int,
        classification: int,
        start: datetime.date,
        end: datetime.date,
    ) -> dict[str, pd.Series] | None:
        """Fetch one NED type ID and return ``{"mw": Series, "emission": Series|None}``."""
        records = self._fetch_records(type_id, classification, start, end)
        if not records:
            return None

        df = pd.DataFrame(records)
        if "validfrom" not in df.columns or "volume" not in df.columns:
            return None
        df["validfrom"] = pd.to_datetime(df["validfrom"])
        df = df.set_index("validfrom")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")

        mw = (df["volume"] / 1000.0).rename("mw")  # kWh per hour → MW
        out: dict[str, pd.Series] = {"mw": mw}
        if "emission" in df.columns:
            out["emission"] = pd.to_numeric(df["emission"], errors="coerce").rename("emission")
        return out

    def _fetch_all(self, params: dict) -> list[dict]:
        """Fetch every page of a NED query (the API caps pages at 200 records).

        Follows ``hydra:view.hydra:next`` until the final page.  A 429 rate-limit
        response is retried with a short backoff; other errors propagate.
        """
        records: list[dict] = []
        page = 1
        while True:
            paged = {**params, "page": page}
            body: dict = {}
            for attempt in range(4):
                try:
                    resp = requests.get(
                        _BASE_URL,
                        headers=self._headers,
                        params=paged,
                        timeout=30,
                    )
                    if resp.status_code == 429:
                        time.sleep(5.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    body = resp.json()
                    break
                except requests.RequestException as exc:
                    if attempt == 3:
                        raise DownloadError(f"NED request failed: {exc}") from exc
                    time.sleep(2.0 * (attempt + 1))
            else:
                raise DownloadError("NED rate-limited after retries")

            records.extend(body.get("hydra:member", []))
            if not body.get("hydra:view", {}).get("hydra:next"):
                break
            page += 1
            # NED rate-limit is 200 requests / 5 min (40/min).  Sleep ~1.7s between
            # pages to stay just under it and avoid 429 backoff loops.
            time.sleep(1.7)

        return records

    def _fetch_records(
        self,
        type_id: int,
        classification: int,
        start: datetime.date,
        end: datetime.date,
        *,
        activity: int = 1,
    ) -> list[dict]:
        """Fetch raw NED records for one type ID, paged monthly.

        ``activity`` defaults to 1 (Providing); pass 2 (Consuming), 3 (Import) or
        4 (Export) for the other activity types.
        """
        start_dt = dt(start.year, start.month, start.day)
        end_dt = dt(end.year, end.month, end.day, 23, 59, 59)

        all_records: list[dict] = []
        for chunk_start, chunk_end in self._month_chunks(start_dt, end_dt):
            params = {
                "point": 0,
                "type": type_id,
                "granularity": 5,
                "granularitytimezone": 1,
                "activity": activity,
                "classification": classification,
                "validfrom[after]": chunk_start.strftime("%Y-%m-%d"),
                "validfrom[strictly_before]": chunk_end.strftime("%Y-%m-%d"),
            }
            try:
                all_records.extend(self._fetch_all(params))
            except DownloadError as exc:
                logger.warning("NED type {} request failed: {}", type_id, exc)
                continue

        return all_records

    def _fetch_flow_series(
        self,
        activity: int,
        classification: int,
        start: datetime.date,
        end: datetime.date,
    ) -> pd.Series | None:
        """Fetch cross-border flow (Import=3 / Export=4) of ElectricityMix, in MW."""
        records = self._fetch_records(27, classification, start, end, activity=activity)
        if not records:
            return None
        df = pd.DataFrame(records)
        if "validfrom" not in df.columns or "volume" not in df.columns:
            return None
        df["validfrom"] = pd.to_datetime(df["validfrom"])
        df = df.set_index("validfrom")
        return (pd.to_numeric(df["volume"], errors="coerce") / 1000.0).rename("mw")

    # ── Internal helpers (load) ────────────────────────────────────────────────

    def _download_historical(self, start: datetime.date, end: datetime.date) -> pd.DataFrame | None:
        """Download historical hourly electricity load (consumption), paged monthly.

        Type 59 = ElectricityLoad, activity 2 = Consuming, classification 2 = Current
        (measured).  Previously this queried ``type=1`` (Wind) which is *production*,
        not load — causing the ``residual_load`` feature to be trained on wind output
        and inferred on electricity load.
        """
        start_dt = dt(start.year, start.month, start.day)
        end_dt = dt(end.year, end.month, end.day, 23, 59, 59)

        all_records: list[dict] = []
        for chunk_start, chunk_end in self._month_chunks(start_dt, end_dt):
            params = {
                "point": 0,
                "type": 59,
                "granularity": 5,
                "granularitytimezone": 1,
                "activity": 2,
                "classification": 2,
                "validfrom[after]": chunk_start.strftime("%Y-%m-%d"),
                "validfrom[strictly_before]": chunk_end.strftime("%Y-%m-%d"),
            }
            all_records.extend(self._fetch_all(params))

        if not all_records:
            return None

        df = pd.DataFrame(all_records)
        if "validfrom" in df.columns:
            df["validfrom"] = pd.to_datetime(df["validfrom"])
            df = (
                df.sort_values("validfrom")
                .drop_duplicates(subset=["validfrom"])
                .reset_index(drop=True)
            )
        if "volume" in df.columns:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        return df

    def _download_forecasted(self) -> pd.DataFrame | None:
        """Download 9-day consumption forecast from NED."""
        now = dt.now()
        params = {
            "point": 0,
            "type": 59,
            "granularity": 5,
            "granularitytimezone": 1,
            "activity": 2,
            "classification": 1,
            "validfrom[after]": now.strftime("%Y-%m-%d"),
            "validfrom[strictly_before]": (now + timedelta(days=9)).strftime("%Y-%m-%d"),
            "itemsPerPage": 200,
        }
        try:
            resp = requests.get(
                _BASE_URL,
                headers=self._headers,
                params=params,  # type: ignore[arg-type]
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json().get("hydra:member", [])
        except requests.RequestException as exc:
            raise DownloadError(f"NED forecast request failed: {exc}") from exc

        if not data:
            return None
        df = pd.DataFrame(data)
        df["validfrom"] = pd.to_datetime(df["validfrom"])
        df = df.sort_values("validfrom").reset_index(drop=True)
        df["forecast_kWh"] = pd.to_numeric(df.get("volume"), errors="coerce")  # type: ignore[call-overload]
        return df[["validfrom", "forecast_kWh"]]

    @staticmethod
    def _month_chunks(start: dt, end: dt) -> list[tuple[dt, dt]]:
        chunks = []
        cur = dt(start.year, start.month, 1)
        while cur < end:
            if cur.month == 12:  # noqa: SIM108
                nxt = dt(cur.year + 1, 1, 1)
            else:
                nxt = dt(cur.year, cur.month + 1, 1)
            chunks.append((cur, nxt))
            cur = nxt
        return chunks
