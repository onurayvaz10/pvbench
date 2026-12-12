"""Old (v2.0) and corrected hourly tables, side by side (Reviewer 2, comment 1).

Compares the normalised target p of every plant in
    veri/islenmis_v2.0/saatlik/NN.parquet   tables behind the v2.0 results
    veri/islenmis/saatlik/NN.parquet        tables rebuilt with the missing-data rules
by period (training, validation and test of the corrected protocol, plus the hours after the test year).

Output: sonuclar/ek_eksik_veri_fark.csv (one row per plant and period) and a summary on screen:
    valid_old, valid_new        valid hours
    same, changed               hours valid in both tables with identical / different value
    zero_to_nan, pos_to_nan     hours valid before (0 / positive) and missing now
    nan_to_valid                hours missing before and valid now
    day_zero_old, day_zero_new  valid hours with p == 0 and mean solar elevation above 5 deg
    max_abs_change              largest change of p among the changed hours
and, per plant, whether the target column is identical (then runs on that plant need not be repeated
unless a tuning choice that depends on other plants changes).

Run:  python eksik_veri_fark_raporu.py [result folder, default ../sonuclar]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pvbench import dataset, features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "veri" / "islenmis_v2.0"
NEW = ROOT / "veri" / "islenmis"
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sonuclar"
OUT = RESULTS / "ek_eksik_veri_fark.csv"


def periods(protocol: dict) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    far = pd.Timestamp("2100-01-01", tz="UTC")
    start = pd.Timestamp("2000-01-01", tz="UTC")
    return [("train", start, protocol["val_start"]), ("val", protocol["val_start"], protocol["test_start"]),
            ("test", protocol["test_start"], protocol["test_end"]), ("after", protocol["test_end"], far)]


def compare(no: int) -> tuple[list[dict], dict]:
    old = pd.read_parquet(OLD / "saatlik" / f"{no:02d}.parquet")
    new = pd.read_parquet(NEW / "saatlik" / f"{no:02d}.parquet")
    index = old.index.union(new.index)
    po, pn = old["p"].reindex(index), new["p"].reindex(index)
    elev = new["elev"].reindex(index).fillna(old["elev"].reindex(index))
    day = elev > 5.0
    prot_old, prot_new = features.protocol(old, no), features.protocol(new, no)
    rows = []
    for name, lo, hi in periods(prot_new):
        sel = (index > lo) & (index <= hi)
        a, b, d = po[sel], pn[sel], day[sel]
        both = a.notna() & b.notna()
        diff = (a - b).abs()[both]
        changed = diff > 1e-9
        rows.append({"no": no, "period": name, "valid_old": int(a.notna().sum()), "valid_new": int(b.notna().sum()),
                     "same": int((~changed).sum()), "changed": int(changed.sum()),
                     "zero_to_nan": int(((a == 0) & b.isna()).sum()), "pos_to_nan": int(((a > 0) & b.isna()).sum()),
                     "nan_to_valid": int((a.isna() & b.notna()).sum()),
                     "day_zero_old": int(((a == 0) & d).sum()), "day_zero_new": int(((b == 0) & d).sum()),
                     "max_abs_change": float(diff[changed].max()) if changed.any() else 0.0})
    identical = bool(po.isna().equals(pn.isna()) and np.allclose(po.fillna(-1.0), pn.fillna(-1.0), rtol=0, atol=1e-12))
    plant = {"no": no, "target_identical": identical, "protocol_old": prot_old["name"], "protocol_new": prot_new["name"],
             "test_start_old": prot_old["test_start"].date(), "test_start_new": prot_new["test_start"].date()}
    return rows, plant


SAMPLES_OUT = RESULTS / "ek_eksik_veri_ornek.csv"


def sample_counts(no: int) -> list[dict]:
    """Training / validation / test samples of the main cells (S1, S2 x h = 1, 24) before and after."""
    rows = []
    for version, folder in (("old", OLD), ("new", NEW)):
        table = pd.read_parquet(folder / "saatlik" / f"{no:02d}.parquet")
        protocol = features.protocol(table, no)
        for info in ("S1", "S2"):
            for horizon in (1, 24):
                s = features.prepare(table, horizon, info, protocol, 24)
                rows.append({"no": no, "version": version, "info": info, "horizon": horizon,
                             "n_train": int(s.train.sum()), "n_val": int(s.val.sum()), "n_test": int(s.test.sum())})
    return rows


def main():
    plants = dataset.load_plants(ROOT)
    rows, summary, samples = [], [], []
    for no in plants.index:
        r, s = compare(int(no))
        rows.extend(r)
        summary.append({**s, "name": plants.loc[no, "name"]})
        samples.extend(sample_counts(int(no)))
    counts = pd.DataFrame(samples).pivot_table(index=["no", "info", "horizon"], columns="version",
                                               values=["n_train", "n_val", "n_test"]).astype(int)
    counts.columns = [f"{a}_{b}" for a, b in counts.columns]
    counts.reset_index().to_csv(SAMPLES_OUT, index=False, encoding="utf-8-sig")
    table = pd.DataFrame(rows)
    plants_table = pd.DataFrame(summary).set_index("no")
    table = table.join(plants_table, on="no")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    cols = ["valid_old", "valid_new", "changed", "zero_to_nan", "pos_to_nan", "nan_to_valid", "day_zero_old",
            "day_zero_new"]
    print(table.groupby("period")[cols].sum().loc[["train", "val", "test", "after"]].to_string())
    test = table[table["period"] == "test"].set_index("no")
    print(test[["name"] + cols + ["max_abs_change"]].to_string())
    print(plants_table[["name", "target_identical", "protocol_old", "protocol_new", "test_start_old",
                        "test_start_new"]].to_string())
    share = counts.copy()
    for k in ("n_train", "n_val", "n_test"):
        share[k] = (counts[f"{k}_new"] / counts[f"{k}_old"].where(counts[f"{k}_old"] > 0)).round(3)
    low = share[(share[["n_train", "n_val", "n_test"]] < 0.95).any(axis=1)]
    print("cells that keep less than 95 % of a sample set:")
    print(low.to_string() if len(low) else "  none")
    small = counts[(counts["n_train_new"] < 1000) | (counts["n_val_new"] < 200) | (counts["n_test_new"] < 1000)]
    print("cells below the minimum sample counts (1000 / 200 / 1000):")
    print(small.to_string() if len(small) else "  none")
    print(f"-> {OUT}\n-> {SAMPLES_OUT}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
