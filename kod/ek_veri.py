"""Supplementary Data of the paper (machine-readable run-level results) and the way back to the result tables.

    export   <cikti> <sonuclar> <hedef>   writes the journal's Supplementary Data files:
        Supplementary_Data_1_plants.csv        plant metadata as published in Table 1 and Supplementary Table S1a
        Supplementary_Data_2_settings.csv      selected settings: networks (shared rule per cell; per plant in the
                                               tuning-sensitivity run) and ridge/LightGBM (per plant and cell)
        Supplementary_Data_3_runs.zip          every run of every experiment, one CSV per run folder, as written by the
                                               runner (metrics_w*.csv, later_w*.csv, importance_w*.csv concatenated),
                                               and candidates.csv (validation and test error of every ridge/LightGBM
                                               candidate; tuning-sensitivity analysis)
        Supplementary_Data_4_README.txt        description and the table <- file <- script map
    restore  <Supplementary Data folder> <cikti>
        rebuilds the run-folder layout of <cikti> from Supplementary Data 2 and 3, so that the table scripts in this
        folder can be run on it exactly as on the original runs (scripts that need the stored hourly forecasts are
        listed in the README).

The files contain no generation record and no hourly value: only per-run scores (normalised by rated capacity),
sample counts that are also given in Supplementary Table S1b, and settings.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

KINDS = {"metrics": "metrics_w*.csv", "later": "later_w*.csv", "importance": "importance_w*.csv"}
PLANT_COLUMNS = ["no", "name", "country", "source", "source_id", "capacity_kw", "koppen", "raw_resolution_min",
                 "protocol", "val_start", "test_start", "test_end"]
TABLES = [  # (paper item, result file(s) in ../sonuclar, script, run folders it reads); every Supplementary Table
    # names its result file in its caption
    ("Table 2, Fig. 2 and main-benchmark tables", "e1_*.csv", "sonuc_tablolari.py", "ana, ana_icon, ana_s2b"),
    ("Fig. 3 and information-set tables", "e2_*.csv", "e2_tablolari.py", "ana, ana_icon, ana_e2, ana_e2m"),
    ("Forecast age (S2d2)", "s2d2_*.csv", "s2d2_tablosu.py", "ana_s2d2, ana_icon, ana_e2m"),
    ("Selection rule of the hyper-parameters (E11)", "ayar_duyarliligi_*.csv", "ayar_duyarliligi.py",
     "ana, ana_icon, ana_gru_santral, ayar, ayar_icon (+ candidates.csv)"),
    ("Fig. 6, equal size", "e3_*.csv", "e3_tablolari.py", "ana, ana_icon, ana_e3"),
    ("Input importance", "e5_*.csv", "e5_tablolari.py", "e5_onem, ana_e5ma, ana"),
    ("Fig. 5, horizons", "e9_*.csv", "e9_tablolari.py", "ana_e9, ana, ana_icon"),
    ("Second test year", "e10_*.csv", "ikinci_yil_tablosu.py", "e10, e10_ref"),
    ("Selected configurations, layers", "ek_secilen_ayarlar.csv, ek_mimari_*.csv", "mimari_tablolari.py",
     "ayar* (selected.csv)"),
]
NEEDS_PLANT_LIST = ["istatistik.py (tests and ranks; also needs the stored forecasts for the Diebold-Mariano part)",
                    "e6_tablolari.py (unseen plants: distances between plants)",
                    "e8_tablolari.py (sub-hourly resolution: also needs veri/islenmis/altsaatlik_envanter.csv)"]
NEEDS_RECORDS = ["tablo_santraller.py (Table 1, Supplementary Tables S1a and S1b) and yanlilik_konum.py, which reads its "
                 "output", "ek_tablolar.py (location part)", "hizalama_denetimi.py", "duzey_kaymasi.py",
                 "katmanli_analiz.py", "ham_sureklilik.py", "saat_siniri_denetimi.py", "epias_denetimi.py",
                 "dislama_denetimi.py", "eksik_veri_fark_raporu.py"]
NEEDS_FORECASTS = ["istatistik.py (Diebold-Mariano part)", "sekiller.py (Figs. 4 and S5)",
                   "olcum_zamani.py (also needs the raw records)",
                   "pvbench.importance / unseen / resolution / later (the experiments themselves)"]


def _read(folder: Path, pattern: str) -> pd.DataFrame:
    parts = [pd.read_csv(p) for p in sorted(folder.glob(pattern))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def settings(out: Path) -> pd.DataFrame:
    rows = []
    for folder in sorted(p for p in out.iterdir() if p.is_dir()):
        for name, rule in (("selected.csv", "shared: mean validation RMSE over the tuning plants"),
                           ("selected_per_plant.csv", "per plant: own validation RMSE")):
            if (folder / name).exists():
                rows.append(pd.read_csv(folder / name).assign(folder=folder.name, rule=rule))
        for path in sorted(folder.glob("pred/*/*_config.json")):
            no, h, info = path.parent.name.split("_", 2)
            model = path.name[: -len("_config.json")]
            cfg = json.loads(path.read_text())
            rows.append(pd.DataFrame([{"folder": folder.name, "rule": "per plant: own validation RMSE",
                                       "plant": int(no), "horizon": int(h[1:]), "info": info, "model": model, **cfg}]))
    first = ["folder", "rule", "plant", "horizon", "info", "model"]
    if not rows:
        return pd.DataFrame(columns=first)
    df = pd.concat(rows, ignore_index=True)
    return df[first + [c for c in df.columns if c not in first]].sort_values(first, na_position="first")


def export(out: Path, results: Path, target: Path):
    import ayar_duyarliligi

    target.mkdir(parents=True, exist_ok=True)
    plants = pd.read_csv(results / "tablo_santraller.csv", encoding="utf-8-sig")
    plants[[c for c in PLANT_COLUMNS if c in plants.columns]].to_csv(target / "Supplementary_Data_1_plants.csv",
                                                                       index=False, encoding="utf-8")
    settings(out).to_csv(target / "Supplementary_Data_2_settings.csv", index=False, encoding="utf-8")
    listing = []
    with zipfile.ZipFile(target / "Supplementary_Data_3_runs.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for folder in sorted(p for p in out.iterdir() if p.is_dir()):
            for kind, pattern in KINDS.items():
                df = _read(folder, pattern)
                if df.empty:
                    continue
                name = f"{folder.name}__{kind}.csv"
                z.writestr(name, df.to_csv(index=False))
                listing.append((name, len(df)))
        cand = ayar_duyarliligi.candidate_scores(out)
        if not cand.empty:
            z.writestr("candidates.csv", cand.to_csv(index=False))
            listing.append(("candidates.csv", len(cand)))
        for path in sorted(out.glob("*.json")):          # e2_modeller.json: the four networks chosen for E2, E8, E9
            z.write(path, path.name)
            listing.append((path.name, 1))
    readme(target, listing)
    for name, n in listing:
        print(f"{name:<40} {n:>7} satir")


def readme(target: Path, listing):
    lines = [
        "Supplementary Data of: A multi-site benchmark of deep learning models for photovoltaic power forecasting",
        "",
        "Supplementary_Data_1_plants.csv    plant number, name, country, data source and identifier, rated capacity (kW),",
        "                                   Koppen-Geiger class, raw resolution (min), split protocol and periods.",
        "Supplementary_Data_2_settings.csv  selected settings. folder = run folder; rule = how the setting was selected.",
        "                                   Networks: width multiplier, dropout, learning rate, batch size (shared rule:",
        "                                   one setting per horizon, information set and network; per plant: one per",
        "                                   plant as well). Ridge: alpha. LightGBM: learning rate, leaves, minimum child",
        "                                   samples, feature fraction, L2 penalty, trees (early stopping).",
        "Supplementary_Data_3_runs.zip      one CSV per run folder and output type:",
    ]
    lines += [f"    {name:<36} {n:>7} rows" for name, n in listing]
    lines += [
        "",
        "Columns of the run files: stage (tune/main), plant, name, protocol, horizon (h), info (information set), model,",
        "seed, trial, status, network settings, sample counts (n_train, n_val, n_test, n = test hours scored, n_day =",
        "daytime test hours), params, epochs, fit_s (s), val_rmse, and test metrics: nrmse, nmae, nmbe (% of rated",
        "capacity), r2, theil_u2, mase, the same for daytime hours (suffix _day), mape_02/05/10 (MAPE with power",
        "thresholds of 2, 5 and 10 % of rated capacity). rmse and mae are the same errors as fractions of rated capacity.",
        "candidates.csv: validation RMSE and test nRMSE of every ridge/LightGBM candidate (tuning-sensitivity analysis).",
        "e2_modeller.json: the four networks selected by validation error for the follow-up experiments.",
        "",
        "Rebuilding the tables. With the code archive (https://doi.org/10.5281/zenodo.24400400, latest version):",
        "    python ek_veri.py restore <folder with these files> <run folder>",
        "    python <script> <run folder> <result folder>        (scripts below)",
        "Every Supplementary Table names its result file in its caption.",
        "",
        "Paper item | result files | script | run folders read",
    ]
    lines += [f"{a} | {b} | {c} | {d}" for a, b, c, d in TABLES]
    lines += ["", "The following scripts need files that are not distributed, because they contain or are derived from "
              "the generation records:",
              "  the plant list veri/santraller.csv (coordinates and time zones; see Supplementary Tables S1a and S2):"]
    lines += [f"    {s}" for s in NEEDS_PLANT_LIST]
    lines += ["  the processed hourly tables (veri/islenmis) or the raw records:"] + [f"    {s}" for s in NEEDS_RECORDS]
    lines += ["  the stored hourly forecasts:"] + [f"    {s}" for s in NEEDS_FORECASTS]
    (target / "Supplementary_Data_4_README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def restore(source: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    pattern = {kind: p.replace("*", "0") for kind, p in KINDS.items()}
    with zipfile.ZipFile(source / "Supplementary_Data_3_runs.zip") as z:
        for name in z.namelist():
            data = z.read(name)
            if "__" not in name:                         # candidates.csv, e2_modeller.json
                (out / name).write_bytes(data)
                continue
            folder, kind = name[: -len(".csv")].split("__")
            (out / folder).mkdir(exist_ok=True)
            (out / folder / pattern[kind]).write_bytes(data)
    s = pd.read_csv(source / "Supplementary_Data_2_settings.csv")
    for (folder, rule), part in s.groupby(["folder", "rule"]):
        (out / folder).mkdir(exist_ok=True)
        if rule.startswith("shared"):
            part.drop(columns=["folder", "rule", "plant"]).dropna(axis=1, how="all").to_csv(
                out / folder / "selected.csv", index=False)
        elif "trial" in part and part["trial"].notna().any():      # per-plant network selection
            part.drop(columns=["folder", "rule"]).dropna(axis=1, how="all").to_csv(
                out / folder / "selected_per_plant.csv", index=False)
    print(f"run folders rebuilt in {out}")


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "export" and len(sys.argv) == 5:
        export(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    elif command == "restore" and len(sys.argv) == 4:
        restore(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
