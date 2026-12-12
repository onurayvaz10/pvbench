"""Hourly modelling table for every plant: target, quality control, solar geometry, weather.

One table per plant, indexed by the END of the averaging hour in UTC:

    power_kw, p            interval-averaged AC power; p = power_kw / rated capacity (NaN = missing)
    cs_ghi, elev, elev_max clear-sky GHI (W/m2, hourly mean), solar elevation (mean, max over the hour)
    era_*                  ERA5-based reanalysis (Open-Meteo archive) valid at the label time
    nwp_*, nwp2_*          archived NWP forecast for the label time, issued 24 h / 48 h earlier

Radiation variables of Open-Meteo are means over the preceding hour, i.e. the same
hour as the power value. Nothing is interpolated or smoothed.

Quality control (target only; flagged hours become NaN and their windows are dropped):
    parser      hour not fully covered by valid records, counter jumps, > 1.15 x capacity,
                zero generation assumed without records while the sun is up (see pvbench.pvoutput)
    night       sun below -3 deg during the whole hour but power > 1 % of capacity
    stuck       eight or more consecutive hours with the same positive value
    counter     PVOutput: energy-based value exactly 0 while the instantaneous power reported in the
                same hour averages at least 2 % of capacity (the energy counter did not move)
    mismatch    EPIAS: sun above the horizon and settlement (UEVM) and TEIAS real-time generation
                differ by more than 5 % of capacity; a local day with two or more such hours loses
                all its hours with the sun above the horizon (shifted or partial settlement records)
    zero_day    every remaining valid hour of a local day with mean solar elevation above 5 deg is
                exactly 0 (outage, snow cover and unrecorded logger faults cannot be told apart)

Run:  python -m pvbench.dataset        (from the `kod` folder)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import epias, pvoutput

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "veri" / "ham"
OUT = ROOT / "veri" / "islenmis"
START = pd.Timestamp("2022-12-01", tz="UTC")           # first hour label is START + 1 h
WEATHER = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation", "temperature_2m",
           "relative_humidity_2m", "wind_speed_10m", "cloud_cover"]
NIGHT_ELEVATION, NIGHT_SHARE, STUCK_HOURS = -3.0, 0.01, 8
COUNTER_SHARE, MISMATCH_SHARE, MISMATCH_DAY_HOURS, ZERO_DAY_ELEVATION = 0.02, 0.05, 2, 5.0
PVOUTPUT_AUDIT = "pvoutput_api_denetim"      # API responses that replace website records (veri/ham/...)
EPIAS = "epias_denetim"                      # EPIAS re-fetch with every raw response kept (veri/ham/...)


def load_plants(root=ROOT) -> pd.DataFrame:
    """Active plants with capacity, source id, time zone and verified coordinates."""
    plants = pd.read_csv(root / "veri" / "santraller.csv", sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    plants = plants[(plants["atla"] == "") & plants["kaynak"].isin(["pvoutput", "epias"])]
    sites = pd.read_csv(root / "veri" / "konum_dogrulama.csv", sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    sites = sites.set_index("no")
    rows = []
    for _, r in plants.iterrows():
        s = sites.loc[r["no"]]
        rows.append({"no": int(r["no"]), "name": r["ad"], "country": r["ulke"], "source": r["kaynak"],
                     "sid": r["sid"], "capacity_kw": float(r["kapasite_kw"]),
                     "tz": s["saat_dilimi"] or "Europe/Istanbul",
                     "lat": float(s["enlem"]), "lon": float(s["boylam"])})
    return pd.DataFrame(rows).set_index("no")


def read_openmeteo(folder, kind) -> tuple[pd.DataFrame, float]:
    """All yearly files of one kind ('arsiv', 'icon' or 'tahmin') as one UTC-indexed table, and the grid elevation."""
    parts, elevation = [], np.nan
    for path in sorted(Path(folder).glob(f"{kind}_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        hourly = pd.DataFrame(data["hourly"])
        hourly.index = pd.to_datetime(hourly.pop("time"), utc=True)
        parts.append(hourly.astype(float))
        elevation = float(data.get("elevation", elevation))
    table = pd.concat(parts)
    return table[~table.index.duplicated(keep="last")].sort_index(), elevation


def solar_geometry(index: pd.DatetimeIndex, lat, lon, altitude=0.0) -> pd.DataFrame:
    """Hourly means over the hour ending at each label (six 10-minute points)."""
    import pvlib

    offsets = pd.to_timedelta(np.arange(55, 0, -10), unit="min")
    naive = index.tz_convert("UTC").tz_localize(None)
    times = pd.DatetimeIndex(np.concatenate([(naive - o).to_numpy() for o in offsets])).tz_localize("UTC")
    site = pvlib.location.Location(lat, lon, altitude=0.0 if not np.isfinite(altitude) else altitude)
    position = site.get_solarposition(times)
    clear = site.get_clearsky(times, model="ineichen", solar_position=position)
    n = len(index)
    ghi = clear["ghi"].to_numpy().reshape(len(offsets), n)
    elevation = position["apparent_elevation"].to_numpy().reshape(len(offsets), n)
    return pd.DataFrame({"cs_ghi": ghi.mean(0), "elev": elevation.mean(0), "elev_max": elevation.max(0)}, index=index)


def _runs(values: np.ndarray) -> np.ndarray:
    """Length of the run of identical consecutive values that each element belongs to."""
    change = np.r_[True, values[1:] != values[:-1]]
    run_id = np.cumsum(change) - 1
    return np.bincount(run_id)[run_id]


def _local_day(index: pd.DatetimeIndex, tz: str) -> np.ndarray:
    """Local calendar day of each hour (labels are hour ends, so the middle of the hour is used)."""
    return (index - pd.Timedelta(minutes=30)).tz_convert(tz).normalize().tz_localize(None).to_numpy()


def quality_flags(table: pd.DataFrame, cap: float, source: str, tz: str) -> dict:
    """Boolean masks of the quality-control rules (see the module docstring), applied in this order."""
    power = table["power_kw"]
    parsed = power.notna()
    values = power.to_numpy()
    night = (parsed & (table["elev_max"] < NIGHT_ELEVATION) & (power > NIGHT_SHARE * cap)).to_numpy()
    stuck = parsed.to_numpy() & (values > 0) & (_runs(np.where(np.isfinite(values), values, -1.0)) >= STUCK_HOURS)
    inst = table["power_inst_kw"] if "power_inst_kw" in table else pd.Series(np.nan, index=table.index)
    counter = np.zeros(len(table), bool)
    mismatch = np.zeros(len(table), bool)
    day = _local_day(table.index, tz)
    if source == "pvoutput":
        counter = (parsed & (power == 0) & (inst >= COUNTER_SHARE * cap)).to_numpy()
    else:
        sun_up = (table["elev_max"] > 0).to_numpy()
        hour = parsed.to_numpy() & inst.notna().to_numpy() & sun_up & \
            ((power - inst).abs() > MISMATCH_SHARE * cap).to_numpy()
        per_day = pd.Series(hour).groupby(day).transform("sum").to_numpy()
        mismatch = hour | ((per_day >= MISMATCH_DAY_HOURS) & sun_up)
    kept = parsed.to_numpy() & ~(night | stuck | counter | mismatch)
    bright = (table["elev"] > ZERO_DAY_ELEVATION).to_numpy()
    candidate = kept & bright
    frame = pd.DataFrame({"day": day, "n": candidate, "zero": candidate & (values == 0)})
    counts = frame.groupby("day")[["n", "zero"]].transform("sum")
    zero_day = bright & (counts["n"].to_numpy() > 0) & (counts["n"].to_numpy() == counts["zero"].to_numpy()) & kept
    return {"night": night, "stuck": stuck, "counter": counter, "mismatch": mismatch, "zero_day": zero_day}


def build_plant(plant, root=ROOT) -> tuple[pd.DataFrame, dict]:
    """Hourly table and an inventory record for one plant (a row of `load_plants`)."""
    raw = root / "veri" / "ham"
    cap = plant["capacity_kw"]
    if plant["source"] == "epias":
        power = epias.hourly_power(raw / EPIAS / "uevm" / f"{plant['sid']}.csv", cap,
                                   raw / EPIAS / "gercek_zamanli" / f"{plant['sid']}.csv")
    else:
        power = pvoutput.hourly_power(raw / "pvoutput" / plant["sid"], plant["tz"], cap,
                                      lat=plant["lat"], lon=plant["lon"], audit_root=raw / PVOUTPUT_AUDIT)
    weather_dir = raw / "openmeteo" / f"{plant.name:02d}"
    era, altitude = read_openmeteo(weather_dir, "arsiv")
    # Archived forecasts. `icon`: one global model (DWD ICON) for every plant -> columns nwp_*, nwp2_*.
    # `tahmin`: Open-Meteo's default `best_match`, whose source model changes in summer 2024 for the
    # plants in NL, BE, LU, HU and UK -> columns nwpbm_*, kept only for the sensitivity comparison.
    nwp, _ = read_openmeteo(weather_dir, "icon")
    best, _ = read_openmeteo(weather_dir, "tahmin")

    end = min(power.index.max(), era.index.max())
    index = pd.date_range(START + pd.Timedelta(hours=1), end, freq="h", name="time_utc_end")
    table = power.reindex(index)
    table["valid_fraction"] = table["valid_fraction"].fillna(0.0)
    table = table.join(solar_geometry(index, plant["lat"], plant["lon"], altitude))

    parsed = table["power_kw"].notna()
    flags = quality_flags(table, cap, plant["source"], plant["tz"])
    flagged = np.logical_or.reduce(list(flags.values()))
    table.loc[flagged, "power_kw"] = np.nan
    table["p"] = table["power_kw"] / cap

    for name in WEATHER:
        table[f"era_{name}"] = era[name].reindex(index)
        table[f"nwp_{name}"] = nwp[f"{name}_previous_day1"].reindex(index)
        table[f"nwp2_{name}"] = nwp[f"{name}_previous_day2"].reindex(index)
        table[f"nwpbm_{name}"] = best[f"{name}_previous_day1"].reindex(index)

    ok = table["p"].notna()
    have = power["valid_fraction"].reindex(index).fillna(0) > 0
    first, last = (ok[ok].index.min(), ok[ok].index.max()) if ok.any() else (pd.NaT, pd.NaT)
    span = (index >= first) & (index <= last) if ok.any() else np.zeros(len(index), bool)
    day = table["elev"] > 5.0

    def count(mask) -> int:
        """Hours of `mask` between the first and the last valid hour (the masks below are disjoint)."""
        return int((np.asarray(mask, dtype=bool) & span).sum())

    def share(lo, hi):
        sel = (index > pd.Timestamp(lo, tz="UTC")) & (index <= pd.Timestamp(hi, tz="UTC"))
        return float(ok[sel].mean()) if sel.any() else np.nan

    record = {"no": plant.name, "name": plant["name"], "country": plant["country"], "source": plant["source"],
              "id": plant["sid"], "capacity_kw": cap, "tz": plant["tz"], "lat": plant["lat"], "lon": plant["lon"],
              "first_valid": first, "last_valid": last, "hours_in_span": int(span.sum()),
              "hours_valid": int(ok.sum()), "valid_share_in_span": float(ok[span].mean()) if span.any() else np.nan,
              "hours_with_records": int(have.sum()),
              "excluded_parser": count(have & ~parsed), "excluded_night": count(flags["night"]),
              "excluded_stuck": count(flags["stuck"] & ~flags["night"]),
              "excluded_counter": count(flags["counter"] & ~(flags["night"] | flags["stuck"])),
              "excluded_mismatch": count(flags["mismatch"] & parsed.to_numpy()
                                         & ~(flags["night"] | flags["stuck"] | flags["counter"])),
              "excluded_zero_day": count(flags["zero_day"]),
              "daytime_valid_share_in_span": float(ok[span & day.to_numpy()].mean()) if span.any() else np.nan,
              "valid_2022-12_2024-11": share("2022-12-01", "2024-12-01"),
              "valid_2024-12_2025-11": share("2024-12-01", "2025-12-01"),
              "valid_2025-12_end": share("2025-12-01", "2100-01-01"),
              "nwp_first": table["nwp_shortwave_radiation"].first_valid_index(),
              "p_max": float(table["p"].max()), "p99": float(table["p"].quantile(0.99)),
              "mean_daytime_p": float(table.loc[day, "p"].mean())}
    return table, record


def load_table(no, root=ROOT) -> pd.DataFrame:
    return pd.read_parquet(root / "veri" / "islenmis" / "saatlik" / f"{int(no):02d}.parquet")


def main(root=ROOT):
    out = root / "veri" / "islenmis"
    (out / "saatlik").mkdir(parents=True, exist_ok=True)
    records = []
    for no, plant in load_plants(root).iterrows():
        table, record = build_plant(plant, root)
        target = out / "saatlik" / f"{no:02d}.parquet"
        tmp = target.with_suffix(".parquet.tmp")
        table.to_parquet(tmp)
        os.replace(tmp, target)                     # atomic: a running worker never reads a half-written table
        records.append(record)
        print(f"{no:>2} {plant['name']:<28} {record['first_valid']:%Y-%m-%d}..{record['last_valid']:%Y-%m-%d}  "
              f"valid {record['valid_share_in_span']:.3f}  pre {record['valid_2022-12_2024-11']:.2f}  "
              f"test {record['valid_2024-12_2025-11']:.2f}  post {record['valid_2025-12_end']:.2f}  "
              f"excl p/n/s/c/m/z {record['excluded_parser']}/{record['excluded_night']}/{record['excluded_stuck']}/"
              f"{record['excluded_counter']}/{record['excluded_mismatch']}/{record['excluded_zero_day']}  "
              f"p99 {record['p99']:.2f}", flush=True)
    pd.DataFrame(records).to_csv(out / "envanter.csv", sep=";", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
