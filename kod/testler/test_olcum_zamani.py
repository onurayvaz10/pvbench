"""Measurement-time flags (olcum_zamani.py): which hourly values depend on a reading taken after the hour."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import olcum_zamani as O  # noqa: E402
from pvbench import pvoutput as P  # noqa: E402


def records(times, kw=6.0):
    local = pd.to_datetime([f"2025-06-15 {t}" for t in times])
    minutes = (local - local[0]).total_seconds().to_numpy() / 60.0
    return pd.DataFrame({"local": local, "energy_wh": minutes * kw * 1000.0 / 60.0, "power_w": kw * 1000.0})


def flags_at(flags, stamp):
    return flags.loc[pd.Timestamp(f"2025-06-15 {stamp}", tz="UTC")]


class FlagTests(unittest.TestCase):
    def setUp(self):
        # UTC time zone; records every 10 min from 06:00, except a gap 10:50 -> 11:10 across the 11:00 boundary
        times = [f"{h:02d}:{m:02d}" for h in range(6, 15) for m in range(0, 60, 10)]
        times = [t for t in times if t != "11:00"]
        self.iv = P.build_intervals(records(times), "UTC", 10.0)
        self.flags = O.hourly_flags(self.iv)

    def test_interval_columns(self):
        self.assertIn("info_s", self.iv.columns)
        rec = self.iv[self.iv["kind"] == "record"]
        self.assertTrue((rec["info_s"] == rec["end"]).all())

    def test_straddling_positive_interval(self):
        f = flags_at(self.flags, "11:00")
        self.assertTrue(f["pos"])
        self.assertTrue(f["origin"])
        self.assertAlmostEqual(f["late_min"], 10.0)

    def test_boundary_reading_is_not_late(self):
        f = flags_at(self.flags, "10:00")                 # a record exactly at 10:00 closes the hour
        self.assertFalse(f["pos"])
        self.assertFalse(f["origin"])

    def test_zeros_before_first_record(self):
        f = flags_at(self.flags, "05:00")                 # zero assumed before 06:00, confirmed by the 06:00 record
        self.assertFalse(f["pos"])
        self.assertTrue(f["origin"])

    def test_zeros_after_last_record_known_at_midnight(self):
        f = flags_at(self.flags, "16:00")
        self.assertFalse(f["pos"])
        self.assertTrue(f["origin"])

    def test_window_uses_the_origin_as_cut_off(self):
        self.assertFalse(flags_at(self.flags, "12:00")["window"])    # the 11:10 reading precedes a 12:00 origin
        self.assertTrue(flags_at(self.flags, "05:00")["window"])     # night zeros are confirmed at 06:00

    def test_same_series_as_before(self):
        hourly = P.hourly_from_intervals(self.iv, 10.0)["power_kw"]
        self.assertTrue(np.isclose(hourly[pd.Timestamp("2025-06-15 11:00", tz="UTC")], 6.0))


if __name__ == "__main__":
    unittest.main()
