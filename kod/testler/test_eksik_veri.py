"""Missing-data rules (denetim/eksik_veri_kurali.md): no missing value may become a zero."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvbench import dataset as D  # noqa: E402
from pvbench import pvoutput as P  # noqa: E402

BERLIN = (52.52, 13.40)          # 15 June: sun above 5 deg from about 05:30 to 21:00 CEST


def day_records(day="2025-06-15", start="06:00", end="18:00", kw=6.0, counter0=0.0, step_min=5):
    local = pd.date_range(f"{day} {start}", f"{day} {end}", freq=f"{step_min}min")
    energy = counter0 + np.arange(len(local)) * kw * 1000.0 * step_min / 60.0
    return pd.DataFrame({"local": local, "energy_wh": energy, "power_w": kw * 1000.0})


def hourly(raw, geometry=True, capacity=10.0):
    sun = P.sun_for_raw(raw, "Europe/Berlin", *BERLIN) if geometry else None
    return P.hourly_from_intervals(P.build_intervals(raw, "Europe/Berlin", capacity, sun=sun), capacity)["power_kw"]


def at(series, stamp):
    return series[pd.Timestamp(stamp, tz="UTC")]


class GeometryTests(unittest.TestCase):
    def test_sun_lookup(self):
        sun = P.sun_elevation(*BERLIN, pd.Timestamp("2025-06-15", tz="UTC").timestamp(),
                              pd.Timestamp("2025-06-16", tz="UTC").timestamp())
        noon = pd.Timestamp("2025-06-15 11:00", tz="UTC").timestamp()
        night = pd.Timestamp("2025-06-15 23:00", tz="UTC").timestamp()
        self.assertGreater(float(sun(noon)), 55.0)
        self.assertLess(float(sun(night)), -5.0)

    def test_late_first_record_morning_is_missing_not_zero(self):
        raw = day_records(start="12:00")                          # logger starts at noon, counter from 0
        old = hourly(raw, geometry=False)
        new = hourly(raw)
        self.assertEqual(at(old, "2025-06-15 08:00"), 0.0)        # old rule: morning assumed zero
        self.assertTrue(np.isnan(at(new, "2025-06-15 08:00")))    # sun up, no records: missing
        self.assertTrue(np.isnan(at(new, "2025-06-15 04:00")))    # 05:00-06:00 CEST, sun crosses 5 deg
        self.assertEqual(at(new, "2025-06-15 02:00"), 0.0)        # 03:00-04:00 CEST, sun below the horizon
        self.assertAlmostEqual(at(new, "2025-06-15 11:00"), 6.0)

    def test_idle_first_and_last_record_support_zero(self):
        raw = day_records(start="12:00", end="15:00")                 # late start, early end (shading)
        raw.loc[raw.index[0], "power_w"] = 100.0                      # first record: 1 % of capacity, counter at 0
        raw.loc[raw.index[-1], "power_w"] = 150.0                     # last record: 1.5 % of capacity
        new = hourly(raw)
        self.assertEqual(at(new, "2025-06-15 08:00"), 0.0)            # record shows generation only starting
        self.assertEqual(at(new, "2025-06-15 15:00"), 0.0)            # record shows generation has stopped
        busy = day_records(start="12:00", end="15:00")                # same times, plant at 60 % at both records
        self.assertTrue(np.isnan(at(hourly(busy), "2025-06-15 08:00")))
        self.assertTrue(np.isnan(at(hourly(busy), "2025-06-15 15:00")))

    def test_early_last_record_afternoon_is_missing_not_zero(self):
        raw = day_records(end="12:00")
        self.assertEqual(at(hourly(raw, geometry=False), "2025-06-15 13:00"), 0.0)
        new = hourly(raw)
        self.assertTrue(np.isnan(at(new, "2025-06-15 13:00")))
        self.assertTrue(np.isnan(at(new, "2025-06-15 18:00")))    # 19:00-20:00 CEST, sun still above 5 deg
        self.assertEqual(at(new, "2025-06-15 21:00"), 0.0)        # 22:00-23:00 CEST, after sunset

    def test_normal_day_unchanged(self):
        raw = pd.concat([day_records(start="00:00", end="23:55", kw=0.0),])
        raw.loc[(raw["local"] >= "2025-06-15 06:00") & (raw["local"] < "2025-06-15 18:00"), "power_w"] = 6000.0
        steps = np.where((raw["local"] > "2025-06-15 06:00") & (raw["local"] <= "2025-06-15 18:00"), 500.0, 0.0)
        raw["energy_wh"] = np.cumsum(steps)
        old, new = hourly(raw, geometry=False), hourly(raw)
        both = old.notna() & new.notna()
        self.assertTrue((old.notna() == new.notna()).all())       # records all day: nothing changes
        self.assertTrue(np.allclose(old[both], new[both]))

    def test_long_flat_gap(self):
        day = pd.DataFrame({"local": pd.to_datetime(["2025-06-15 06:00", "2025-06-15 09:00", "2025-06-15 09:05"]),
                            "energy_wh": [0.0, 0.0, 500.0], "power_w": [0.0, 0.0, 6000.0]})
        self.assertEqual(at(hourly(day, geometry=False), "2025-06-15 06:00"), 0.0)
        self.assertTrue(np.isnan(at(hourly(day), "2025-06-15 06:00")))     # sun up during the gap: missing
        night = pd.DataFrame({"local": pd.to_datetime(["2025-06-15 00:05", "2025-06-15 03:00", "2025-06-15 03:05"]),
                              "energy_wh": [0.0, 0.0, 0.0], "power_w": [0.0, 0.0, 0.0]})
        self.assertEqual(at(hourly(night), "2025-06-15 00:00"), 0.0)       # 01:00-02:00 CEST, dark gap: zero


class AuditTests(unittest.TestCase):
    def test_api_records_replace_website_days(self):
        root = Path(tempfile.mkdtemp())
        site = root / "pvoutput" / "123"
        site.mkdir(parents=True)
        (site / "2026-11.csv").write_text(
            "20261115,12:00,0,0.000,0,NaN,NaN,NaN,NaN,NaN,NaN\n"          # website shows 0 for an empty value
            "20261115,12:05,0,0.000,0,NaN,NaN,NaN,NaN,NaN,NaN\n"
            "20261116,12:00,0,0.000,0,NaN,NaN,NaN,NaN,NaN,NaN\n"
            "20261117,12:00,700,0.000,50,NaN,NaN,NaN,NaN,NaN,NaN\n", encoding="utf-8")
        audit = root / "pvoutput_api_denetim"
        (audit / "123").mkdir(parents=True)
        (audit / "ilerleme.csv").write_text(
            "sid;tarih;durum;http_kodu;kayit_sayisi;bayt;zaman_utc\n"
            "123;20261115;hata;;0;0;x\n123;20261115;ok;200;2;10;x\n123;20261116;bos;400;0;0;x\n"
            "999;20261117;ok;200;1;10;x\n", encoding="utf-8")
        (audit / "123" / "20261115.txt").write_text(
            "20261115,12:00,NaN,NaN,0,NaN,NaN,NaN,NaN,NaN,NaN;20261115,12:05,40,0.003,480,NaN,NaN,NaN,NaN,NaN,NaN;"
            "20261116,00:00,40,0.003,0,NaN,NaN,NaN,NaN,NaN,NaN", encoding="utf-8")
        raw = P.read_raw(site, audit)
        self.assertEqual(raw["local"].dt.strftime("%Y%m%d %H:%M").tolist(),
                         ["20261115 12:00", "20261115 12:05", "20261117 12:00"])   # 16th: API had no records
        self.assertTrue(np.isnan(raw["energy_wh"].iloc[0]))                     # empty stays empty
        self.assertEqual(raw["energy_wh"].iloc[1], 40.0)
        self.assertEqual(len(P.read_raw(site)), 4)                              # without the audit: as stored


def qc_table(days=2, start="2025-06-15", tz="UTC"):
    index = pd.date_range(f"{start} 01:00", periods=24 * days, freq="h", tz="UTC", name="time_utc_end")
    hour = (index - pd.Timedelta(minutes=30)).hour + 0.5
    elev = 60.0 * np.sin(np.pi * (hour - 6.0) / 12.0)
    table = pd.DataFrame({"power_kw": np.where(elev > 0, 5.0, 0.0), "elev": elev, "elev_max": elev + 5.0}, index=index)
    table["power_inst_kw"] = table["power_kw"]
    return table


class QualityTests(unittest.TestCase):
    def test_counter_contradicts_power(self):
        t = qc_table()
        t.iloc[11, t.columns.get_loc("power_kw")] = 0.0                     # counter flat, inverter reports 5 kW
        f = D.quality_flags(t, 10.0, "pvoutput", "UTC")
        self.assertEqual(int(f["counter"].sum()), 1)
        self.assertTrue(f["counter"][11])
        t.iloc[11, t.columns.get_loc("power_inst_kw")] = 0.1                # 1 % of capacity: not a contradiction
        self.assertEqual(int(D.quality_flags(t, 10.0, "pvoutput", "UTC")["counter"].sum()), 0)

    def test_zero_day(self):
        t = qc_table()
        first = slice(0, 24)
        t.iloc[first, t.columns.get_loc("power_kw")] = 0.0
        t.iloc[first, t.columns.get_loc("power_inst_kw")] = 0.0
        f = D.quality_flags(t, 10.0, "pvoutput", "UTC")
        bright = (t["elev"] > 5.0).to_numpy()
        self.assertTrue(f["zero_day"][:24][bright[:24]].all())              # every bright hour of the zero day
        self.assertFalse(f["zero_day"][:24][~bright[:24]].any())            # night zeros stay
        self.assertFalse(f["zero_day"][24:].any())                          # producing day untouched
        t.iloc[12, t.columns.get_loc("power_kw")] = 0.3                     # one hour with output: real day
        self.assertFalse(D.quality_flags(t, 10.0, "pvoutput", "UTC")["zero_day"].any())

    def test_epias_mismatch_hour_and_day(self):
        t = qc_table()
        t.iloc[12, t.columns.get_loc("power_kw")] = 0.0                     # settlement 0, real-time 5 kW
        f = D.quality_flags(t, 10.0, "epias", "UTC")
        self.assertEqual(int(f["mismatch"].sum()), 1)
        t.iloc[14, t.columns.get_loc("power_kw")] = 1.0                     # second disagreement the same day
        f = D.quality_flags(t, 10.0, "epias", "UTC")
        sun_up = (t["elev_max"] > 0).to_numpy()
        self.assertTrue(f["mismatch"][:24][sun_up[:24]].all())              # whole sunlit day dropped
        self.assertFalse(f["mismatch"][24:].any())
        self.assertFalse(D.quality_flags(t, 10.0, "pvoutput", "UTC")["mismatch"].any())


if __name__ == "__main__":
    unittest.main(verbosity=1)
