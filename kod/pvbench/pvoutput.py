"""Raw PVOutput status records -> hourly UTC series of interval-averaged AC power.

Target definition
-----------------
PVOutput reports, for each status record, the cumulative energy generated since
local midnight (Wh). The hourly target is the energy generated in the hour
divided by one hour, i.e. the interval-averaged AC power in kW. It is obtained
by distributing each energy increment uniformly over the interval between two
consecutive records and integrating over UTC hours.

Time convention
---------------
Records are stamped in the system's configured local time zone. They are
converted to UTC, and every hourly value is labelled with the END of its
averaging hour (the convention Open-Meteo uses for radiation).

Missing data
------------
Nothing is interpolated and a missing value is never replaced by zero. An hour
is valid only if it is fully explained by valid record intervals. Records with
an empty energy value are missing. Zero generation is accepted only where it is
supported by the records or by solar geometry:

* before the first and after the last record of a day, while the sun is at
  most `SUN_LIMIT_DEG` above the horizon (inverters do not report at night),
  or over the whole span if that record itself shows the plant idle (reported
  power at most `QUIET_SHARE` of capacity; for the first record also a
  counter that is still at zero, i.e. generation is only starting); otherwise
  the part of these spans with a higher sun is missing, and the whole span is
  missing if the counter shows that records are missing there;
* across a gap longer than `max_gap_min` only if the counter did not move and
  the sun stayed at most `SUN_LIMIT_DEG` above the horizon during the gap.

Days without records are missing. For the plant-days of the API audit fetch
(`veri/ham/pvoutput_api_denetim`), the API response replaces the records that
were taken from the PVOutput website; a day for which the API returned no
records is missing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_FIELDS = ["date", "time", "energy_wh", "efficiency", "power_w", "avg_power_w", "normalised",
              "cons_energy_wh", "cons_power_w", "temperature_c", "voltage_v"]
SUN_LIMIT_DEG = 5.0          # zero generation is assumed without records only while the sun is this low ...
QUIET_SHARE = 0.02           # ... or when the record next to the span shows the plant idle (power <= 2 % of capacity)
SUN_STEP_S = 600.0           # sampling step of the solar elevation inside unrecorded spans


def read_audit(audit_root, sid) -> tuple[set, list]:
    """API audit fetch of one system: (dates YYYYMMDD that the audit covers, their record rows).
    A date counts as covered if the API answered with records ('ok') or with no records ('bos')."""
    audit_root = Path(audit_root)
    progress = audit_root / "ilerleme.csv"
    if not progress.exists():
        return set(), []
    status = {}
    for line in progress.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split(";")
        if len(parts) >= 3 and parts[0] == str(sid) and parts[2] in ("ok", "bos"):
            status[parts[1]] = parts[2]
    rows = []
    for date, state in sorted(status.items()):
        if state != "ok":
            continue
        body = (audit_root / str(sid) / f"{date}.txt").read_text(encoding="utf-8", errors="replace")
        for record in body.split(";"):
            parts = record.strip().split(",")
            if len(parts) >= 5 and parts[0] == date:          # the API may append the next day's 00:00 record
                rows.append((parts[0] + " " + parts[1], parts[2], parts[4]))
    return set(status), rows


def read_raw(folder, audit_root=None) -> pd.DataFrame:
    """Read all monthly raw files of one system. Returns columns
    local (naive timestamp), energy_wh, power_w; duplicates removed, sorted.
    With `audit_root`, the days covered by the API audit fetch are taken from the API responses."""
    covered, audit_rows = read_audit(audit_root, Path(folder).name) if audit_root else (set(), [])
    rows = []
    for path in sorted(Path(folder).glob("20??-??.csv")):
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split(",")
            if len(parts) >= 5 and parts[0] not in covered:
                rows.append((parts[0] + " " + parts[1], parts[2], parts[4]))
    rows.extend(audit_rows)
    raw = pd.DataFrame(rows, columns=["local", "energy_wh", "power_w"])
    raw["local"] = pd.to_datetime(raw["local"], format="%Y%m%d %H:%M", errors="coerce")
    for col in ("energy_wh", "power_w"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=["local"]).drop_duplicates("local", keep="last").sort_values("local")
    return raw.reset_index(drop=True)


def read_daily_totals(folder) -> pd.Series:
    """Daily generation (Wh) from the Get Output file, indexed by local date."""
    path = Path(folder) / "gunluk.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    data = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(",")
        if len(parts) > 1:
            try:
                data[pd.Timestamp(parts[0]).date()] = float(parts[1])
            except ValueError:
                continue
    return pd.Series(data, dtype=float)


def _to_utc_seconds(local: pd.Series, tz: str) -> np.ndarray:
    """Epoch seconds (float, NaN where the local time is ambiguous or non-existent)."""
    aware = pd.DatetimeIndex(local).tz_localize(tz, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    seconds = (aware.tz_localize(None) - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    return np.asarray(seconds, dtype=float)


def sun_elevation(lat: float, lon: float, start_s: float, end_s: float, step_s=SUN_STEP_S):
    """Callable: UTC epoch seconds -> apparent solar elevation (deg), looked up on a precomputed
    grid of `step_s` covering [start_s, end_s] (linear interpolation between grid points)."""
    import pvlib

    grid = np.arange(np.floor(start_s / step_s) * step_s, end_s + 2 * step_s, step_s)
    times = pd.to_datetime(grid, unit="s", utc=True)
    elevation = pvlib.solarposition.get_solarposition(times, lat, lon)["apparent_elevation"].to_numpy()

    def lookup(seconds):
        return np.interp(np.asarray(seconds, dtype=float), grid, elevation)

    return lookup


def _samples(a: float, b: float, step_s=SUN_STEP_S) -> np.ndarray:
    """Sampling points from a to b inclusive, at most `step_s` apart."""
    n = max(1, int(np.ceil((b - a) / step_s)))
    return np.linspace(a, b, n + 1)


def build_intervals(raw: pd.DataFrame, tz: str, capacity_kw: float, max_gap_min=30.0,
                    daily_totals: pd.Series | None = None, counter_slack_wh=150.0, sun=None,
                    sun_limit=SUN_LIMIT_DEG, quiet_share=QUIET_SHARE) -> pd.DataFrame:
    """Non-overlapping intervals [start, end] (UTC epoch seconds) with the energy
    generated in each and a validity flag.

    For every local day that has records the intervals cover the full day:
    midnight -> first record, record -> record, last record -> next midnight.
    `sun` (UTC epoch seconds -> solar elevation in degrees, see `sun_elevation`) limits
    the zero generation assumed without records to times when the sun is at most
    `sun_limit` above the horizon, unless the neighbouring record shows the plant idle
    (power <= `quiet_share` x capacity); without `sun` no geometric check is made.

    Two further columns describe each interval (they are not used to build the series):
    `kind` (start_zero, start_gap, first, record, end_gap, end_zero) and `info_s`, the time at which
    its energy and validity are known: the reading that closes it (first record of the day for the
    intervals before it) or, after the last record of a day, the following midnight.
    """
    power_w = raw["power_w"] if "power_w" in raw else pd.Series(np.nan, index=raw.index)
    raw = raw.assign(power_w=power_w)
    idle_w = quiet_share * capacity_kw * 1000.0
    raw = raw.dropna(subset=["energy_wh"]).copy()
    raw["utc"] = _to_utc_seconds(raw["local"], tz)
    raw = raw.dropna(subset=["utc"])
    raw["day"] = raw["local"].dt.normalize()
    step = raw.groupby("day")["utc"].diff().median()
    step = float(step) if np.isfinite(step) and step > 0 else 300.0
    cap_wh_per_s = capacity_kw * 1000.0 / 3600.0
    out = []
    days = raw["day"].drop_duplicates()
    midnights = dict(zip(days, _to_utc_seconds(days, tz)))
    next_midnights = dict(zip(days, _to_utc_seconds(days + pd.Timedelta(days=1), tz)))
    for day, group in raw.groupby("day", sort=True):
        t, energy = group["utc"].to_numpy(), group["energy_wh"].to_numpy()
        power = group["power_w"].to_numpy(dtype=float)
        idle_first = bool(np.isfinite(power[0]) and power[0] <= idle_w)
        idle_last = bool(np.isfinite(power[-1]) and power[-1] <= idle_w)
        day_start, day_end = midnights[day], next_midnights[day]
        if not (np.isfinite(day_start) and np.isfinite(day_end)):
            continue
        # midnight -> first record
        first_start = max(day_start, t[0] - step)
        first_ok = energy[0] <= 1.2 * cap_wh_per_s * (t[0] - first_start) + counter_slack_wh
        if first_start > day_start:
            cut = first_start                                        # zero assumed on [day_start, cut]
            if first_ok and sun is not None and not idle_first:
                x = _samples(day_start, first_start)
                high = np.flatnonzero(sun(x) > sun_limit)
                if high.size:
                    cut = x[max(high[0] - 1, 0)]                     # last low sample before the sun rises above the limit
            out.append((day_start, cut, 0.0, first_ok, "start_zero", t[0]))   # invalid if records are missing at day start
            out.append((cut, first_start, 0.0, False, "start_gap", t[0]))     # sun up, no records: missing
        out.append((first_start, t[0], energy[0] if first_ok else 0.0, first_ok, "first", t[0]))
        # record -> record
        duration, delta = np.diff(t), np.diff(energy)
        plausible = (delta >= 0) & (delta <= 1.2 * cap_wh_per_s * duration + counter_slack_wh)
        short = duration <= max_gap_min * 60.0
        dark = np.ones(len(duration), dtype=bool)
        if sun is not None:
            for i in np.flatnonzero(~short & (delta == 0)):
                dark[i] = bool(np.all(sun(_samples(t[i], t[i + 1])) <= sun_limit))
        ok = plausible & (short | ((delta == 0) & dark))
        out.extend(zip(t[:-1], t[1:], np.where(ok, delta, 0.0), ok, ["record"] * len(ok), t[1:]))
        # last record -> next midnight
        end_ok = True
        if daily_totals is not None and day.date() in daily_totals.index:
            total = daily_totals[day.date()]
            end_ok = bool(energy[-1] >= 0.95 * total - counter_slack_wh)   # counter reached the daily total
        if day_end > t[-1]:
            cut = t[-1]                                              # zero assumed on [cut, day_end]
            if sun is not None and not idle_last:
                x = _samples(t[-1], day_end)
                high = np.flatnonzero(sun(x) > sun_limit)
                if high.size:
                    cut = x[min(high[-1] + 1, len(x) - 1)]           # first low sample after the sun sets below the limit
            out.append((t[-1], cut, 0.0, False, "end_gap", day_end))         # sun up, no records: missing
            out.append((cut, day_end, 0.0, end_ok, "end_zero", day_end))
    intervals = pd.DataFrame(out, columns=["start", "end", "energy_wh", "valid", "kind", "info_s"])
    return intervals[intervals["end"] > intervals["start"]].reset_index(drop=True)


def plant_intervals(folder, tz: str, capacity_kw: float, max_gap_min=30.0, lat=None, lon=None,
                    audit_root=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw records and record intervals of one system, exactly as `hourly_power` builds them."""
    raw = read_raw(folder, audit_root)
    totals = read_daily_totals(folder)
    sun = sun_for_raw(raw, tz, lat, lon) if lat is not None and lon is not None else None
    return raw, build_intervals(raw, tz, capacity_kw, max_gap_min, totals if len(totals) else None, sun=sun)


def hourly_from_intervals(intervals: pd.DataFrame, capacity_kw: float, max_ratio=1.15, step_s=3600.0) -> pd.DataFrame:
    """Integrate intervals over UTC hours. Index: end of hour (UTC).
    Columns: power_kw (NaN if the hour is not fully valid), valid_fraction.
    `step_s` other than 3600 gives the same table on a finer grid (resolution experiment)."""
    if intervals.empty:
        return pd.DataFrame(columns=["power_kw", "valid_fraction"])
    if step_s != 3600.0:
        return binned_from_intervals(intervals, capacity_kw, float(step_s), max_ratio)
    start, end = intervals["start"].to_numpy(), intervals["end"].to_numpy()
    duration = end - start
    valid = intervals["valid"].to_numpy(bool)
    knots = np.empty(2 * len(intervals))
    knots[0::2], knots[1::2] = start, end

    def cumulative(per_interval):
        total = np.cumsum(per_interval)
        values = np.empty(2 * len(intervals))
        values[0::2], values[1::2] = total - per_interval, total
        return values

    grid = np.arange(np.floor(start.min() / 3600.0) * 3600.0, np.ceil(end.max() / 3600.0) * 3600.0 + 1.0, 3600.0)
    energy = np.diff(np.interp(grid, knots, cumulative(intervals["energy_wh"].to_numpy())))
    valid_s = np.diff(np.interp(grid, knots, cumulative(np.where(valid, duration, 0.0))))
    power = np.where(valid_s >= 3599.0, energy / 1000.0, np.nan)
    power[power > max_ratio * capacity_kw] = np.nan
    index = pd.to_datetime(grid[1:], unit="s", utc=True)
    return pd.DataFrame({"power_kw": power, "valid_fraction": valid_s / 3600.0}, index=index.rename("time_utc_end"))


def binned_from_intervals(intervals: pd.DataFrame, capacity_kw: float, step_s: float, max_ratio=1.15) -> pd.DataFrame:
    """As `hourly_from_intervals` for bins of `step_s` seconds: interval-averaged power in kW, labelled
    with the END of the bin (UTC); NaN unless the whole bin is covered by valid record intervals."""
    start, end = intervals["start"].to_numpy(), intervals["end"].to_numpy()
    duration = end - start
    valid = intervals["valid"].to_numpy(bool)
    knots = np.empty(2 * len(intervals))
    knots[0::2], knots[1::2] = start, end

    def cumulative(per_interval):
        total = np.cumsum(per_interval)
        values = np.empty(2 * len(intervals))
        values[0::2], values[1::2] = total - per_interval, total
        return values

    grid = np.arange(np.floor(start.min() / step_s) * step_s, np.ceil(end.max() / step_s) * step_s + 1.0, step_s)
    energy = np.diff(np.interp(grid, knots, cumulative(intervals["energy_wh"].to_numpy())))
    valid_s = np.diff(np.interp(grid, knots, cumulative(np.where(valid, duration, 0.0))))
    power = np.where(valid_s >= step_s - 1.0, energy / 1000.0 * (3600.0 / step_s), np.nan)
    power[power > max_ratio * capacity_kw] = np.nan
    index = pd.to_datetime(grid[1:], unit="s", utc=True)
    return pd.DataFrame({"power_kw": power, "valid_fraction": valid_s / step_s}, index=index.rename("time_utc_end"))


def hourly_instantaneous(raw: pd.DataFrame, tz: str) -> pd.Series:
    """Hourly mean of the instantaneous power field (kW), labelled by hour end.
    Used only as a cross-check of the energy-based target."""
    utc = _to_utc_seconds(raw["local"], tz)
    keep = np.isfinite(utc) & raw["power_w"].notna().to_numpy()
    stamps = pd.to_datetime(utc[keep], unit="s", utc=True)
    series = pd.Series(raw["power_w"].to_numpy()[keep] / 1000.0, index=stamps)
    return series.groupby(series.index.ceil("h")).mean().rename("power_inst_kw")


def sun_for_raw(raw: pd.DataFrame, tz: str, lat: float, lon: float):
    """`sun_elevation` covering every local day of `raw` (with a day of margin)."""
    days = raw["local"].dropna()
    if days.empty:
        return None
    lo = _to_utc_seconds(pd.Series([days.min().normalize() - pd.Timedelta(days=1)]), tz)[0]
    hi = _to_utc_seconds(pd.Series([days.max().normalize() + pd.Timedelta(days=2)]), tz)[0]
    return sun_elevation(lat, lon, lo, hi)


def hourly_power(folder, tz: str, capacity_kw: float, max_gap_min=30.0, lat=None, lon=None,
                 audit_root=None) -> pd.DataFrame:
    """Full pipeline for one system folder: raw files -> hourly UTC table.
    `lat`/`lon` enable the solar-geometry checks; `audit_root` the API audit records."""
    raw, intervals = plant_intervals(folder, tz, capacity_kw, max_gap_min, lat, lon, audit_root)
    hourly = hourly_from_intervals(intervals, capacity_kw)
    return hourly.join(hourly_instantaneous(raw, tz), how="left")
