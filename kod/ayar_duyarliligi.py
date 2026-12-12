"""Hakem 2.2 ve 4.1: ayar kuralinin duyarliligi, iki yonde.

Ana kiyasta Ridge ve LightGBM her santral ve hucrede kendi dogrulama hatasiyla secilir; sinir aglari ise alti ayar
santralinde ortak secilen yapilandirmayla butun santrallerde kosar.  Burada iki yontem ayni kurallara getirilir:
  a) Ridge ve LightGBM, aglarla ayni ortak kuralla: aday listesi her santralde aynidir (Ridge alti alfa, LightGBM ayni
     tohumla uretilmis 12 yapilandirma); ayar santrallerinde ortalama dogrulama RMSE'si en dusuk aday butun
     santrallerde kullanilir ("ortak6").  Ek olarak 25 santralin ortalamasiyla secim ("ortak25").
     Her adayin test tahmini ana kosuda kaydedilmistir (<cikti>/ana*/pred/*/<model>_candidates.npz); yeniden
     egitim gerekmez.
  b) GRU, Ridge/LightGBM gibi santral basina: ayni 12 aday, her santralin kendi dogrulama hatasiyla
     (<cikti>/ana_gru_santral; ayar kosulari ayar, ayar_icon ve ayar_gru_santral).
Karsilastirmalar (santral = blok, cift yonlu Wilcoxon, Holm):
  yontemler arasi (aile = bir hucredeki alti karsilastirma):
      Ridge ortak6 - GRU ortak,  LightGBM ortak6 - GRU ortak,  Ridge ortak25 - GRU ortak,  LightGBM ortak25 - GRU ortak,
      Ridge santral - GRU santral,  LightGBM santral - GRU santral
  kural etkisi (aile = bir hucredeki uc karsilastirma):
      Ridge santral - ortak6,  LightGBM santral - ortak6,  GRU santral - ortak
Denetim: santral basina kuralla adaylardan yeniden hesaplanan hata ana kosunun hatasina esit olmalidir.

Cikti: ayar_duyarliligi_hucreler.csv, _ozet.csv, _wilcoxon.csv, _secim.csv
Kullanim:  python ayar_duyarliligi.py <cikti> <sonuclar klasoru>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pvbench import stats  # noqa: E402
from pvbench.experiment import read_metrics  # noqa: E402

SOURCES = {"S1": "ana", "S2": "ana_icon"}
TUNING = {"S1": "ayar", "S2": "ayar_icon"}
CANDIDATE_MODELS = ["ridge", "lightgbm"]
BETWEEN = [("ridge", "shared6", "gru", "shared"), ("lightgbm", "shared6", "gru", "shared"),
           ("ridge", "shared25", "gru", "shared"), ("lightgbm", "shared25", "gru", "shared"),
           ("ridge", "per_plant", "gru", "per_plant"), ("lightgbm", "per_plant", "gru", "per_plant")]
WITHIN = [("ridge", "per_plant", "ridge", "shared6"), ("lightgbm", "per_plant", "lightgbm", "shared6"),
          ("gru", "per_plant", "gru", "shared")]


def candidate_scores(out: Path) -> pd.DataFrame:
    """Validation RMSE and test nRMSE of every Ridge/LightGBM candidate in every plant and cell (from the stored
    forecasts, or from <out>/candidates.csv when the run folders were rebuilt from the Supplementary Data)."""
    if not any((out / folder / "pred").is_dir() for folder in SOURCES.values()) and (out / "candidates.csv").exists():
        return pd.read_csv(out / "candidates.csv")
    rows = []
    for info, folder in SOURCES.items():
        for d in sorted((out / folder / "pred").glob(f"*_h*_{info}")):
            no, h = d.name.split("_")[:2]
            y = pd.read_parquet(d / "target.parquet")["y"].to_numpy(dtype=float)
            ok = np.isfinite(y)
            for model in CANDIDATE_MODELS:
                path = d / f"{model}_candidates.npz"
                if not path.exists():
                    continue
                z = np.load(path)
                test = z["test"].astype(float)[:, ok]
                nrmse = 100 * np.sqrt(np.mean((test - y[ok]) ** 2, axis=1))
                configs = json.loads(str(z["configs"]))
                for k, (v, e, cfg) in enumerate(zip(z["val_rmse"], nrmse, configs)):
                    cfg = {key: val for key, val in cfg.items() if key != "trees"}   # trees: early stopping per plant
                    rows.append({"info": info, "horizon": int(h[1:]), "plant": int(no), "model": model,
                                 "candidate": k, "val_rmse": float(v), "nrmse": float(e),
                                 "config": json.dumps(cfg, sort_keys=True)})
    return pd.DataFrame(rows)


def main():
    out, target = Path(sys.argv[1]), Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=True)
    cand = candidate_scores(out)
    if cand.empty:
        sys.exit("aday dosyasi bulunamadi (<cikti>/ana*/pred/*/*_candidates.npz)")
    same_cfg = cand.groupby(["info", "horizon", "model", "candidate"])["config"].nunique()
    assert (same_cfg == 1).all(), f"aday listesi santraller arasinda farkli: {same_cfg[same_cfg > 1].index.tolist()[:5]}"
    tuners = {info: sorted(read_metrics(out / folder).query("stage == 'tune' and status == 'ok'")["plant"].unique())
              for info, folder in TUNING.items()}

    cell_keys = ["info", "horizon", "model"]
    picks, scores = [], []
    for (info, h, model), g in cand.groupby(cell_keys):
        per = g.loc[g.groupby("plant")["val_rmse"].idxmin()]
        scores.append(per.assign(rule="per_plant")[["info", "horizon", "plant", "model", "rule", "nrmse", "candidate"]])
        for rule, plants in (("shared6", tuners[info]), ("shared25", sorted(g["plant"].unique()))):
            pool = g[g["plant"].isin(plants)]
            n = pool.groupby("candidate")["plant"].nunique()
            mean = pool.groupby("candidate")["val_rmse"].mean()[n == n.max()]
            k = int(mean.idxmin())
            picks.append({"info": info, "horizon": h, "model": model, "rule": rule, "candidate": k,
                          "config": g.loc[g["candidate"] == k, "config"].iloc[0], "plants_used": int(n.max()),
                          "mean_val_rmse": float(mean.min()),
                          "plants_whose_own_choice_is_this": int((per["candidate"] == k).sum()),
                          "plants": int(g["plant"].nunique())})
            scores.append(g[g["candidate"] == k].assign(rule=rule)[
                ["info", "horizon", "plant", "model", "rule", "nrmse", "candidate"]])
    scores = pd.concat(scores, ignore_index=True)

    # check: the per-plant rule reproduces the main-run errors of Ridge and LightGBM
    main_runs = []
    for info, folder in SOURCES.items():
        m = read_metrics(out / folder)
        main_runs.append(m[(m["stage"] == "main") & (m["info"] == info) & (m["status"] == "ok")])
    main_runs = pd.concat(main_runs, ignore_index=True)
    ref = main_runs[main_runs["model"].isin(CANDIDATE_MODELS)].groupby(["info", "horizon", "plant", "model"])["nrmse"].mean()
    check = scores[scores["rule"] == "per_plant"].set_index(["info", "horizon", "plant", "model"])["nrmse"]
    gap = (check - ref.reindex(check.index)).abs()
    assert gap.notna().all() and gap.max() < 0.01, f"adaylardan hesaplanan hata ana kosudan farkli (en buyuk {gap.max()})"

    gru = [main_runs[main_runs["model"] == "gru"].assign(rule="shared")]
    gp = read_metrics(out / "ana_gru_santral")
    gru.append(gp[(gp["stage"] == "main") & (gp["model"] == "gru") & (gp["status"] == "ok")].assign(rule="per_plant"))
    gru = pd.concat(gru, ignore_index=True).groupby(["info", "horizon", "plant", "model", "rule"]).agg(
        nrmse=("nrmse", "mean"), seeds=("seed", "nunique")).reset_index()
    cells = pd.concat([scores, gru], ignore_index=True)
    cells["tuning_plant"] = [p in tuners[i] for i, p in zip(cells["info"], cells["plant"])]
    cells.to_csv(target / "ayar_duyarliligi_hucreler.csv", index=False)
    pd.DataFrame(picks).to_csv(target / "ayar_duyarliligi_secim.csv", index=False)

    summary = cells.groupby(["info", "horizon", "model", "rule"]).agg(
        plants=("plant", "nunique"), nrmse_mean=("nrmse", "mean"), nrmse_median=("nrmse", "median")).reset_index()
    other = cells[~cells["tuning_plant"]].groupby(["info", "horizon", "model", "rule"]).agg(
        plants_non_tuning=("plant", "nunique"), nrmse_mean_non_tuning=("nrmse", "mean")).reset_index()
    summary = summary.merge(other, on=["info", "horizon", "model", "rule"], how="left")
    summary.to_csv(target / "ayar_duyarliligi_ozet.csv", index=False)

    wide = cells.pivot_table(index=["info", "horizon", "plant"], columns=["model", "rule"], values="nrmse")
    tests = []
    for (info, h), w in wide.groupby(level=["info", "horizon"]):
        for family_name, pairs in (("between_methods", BETWEEN), ("tuning_rule", WITHIN)):
            family = []
            for ma, ra, mb, rb in pairs:
                both = w[[(ma, ra), (mb, rb)]].dropna()
                family.append({"info": info, "horizon": h, "family": family_name, "a": f"{ma}_{ra}",
                               "b": f"{mb}_{rb}",
                               **stats.paired_wilcoxon(both[(ma, ra)].to_numpy(), both[(mb, rb)].to_numpy())})
            for row, p in zip(family, stats.holm([f["p"] for f in family])):
                row["p_holm"] = p
                row["holm_family"] = len(family)
                row["mean_ci_lo"], row["mean_ci_hi"] = row.pop("mean_ci")
                row["median_ci_lo"], row["median_ci_hi"] = row.pop("median_ci")
            tests += family
    tests = pd.DataFrame(tests)
    tests.to_csv(target / "ayar_duyarliligi_wilcoxon.csv", index=False)

    pd.set_option("display.width", 250)
    print("ortalama test nRMSE (%), 25 santral:")
    print(summary.pivot_table(index=["info", "horizon"], columns=["model", "rule"], values="nrmse_mean").round(3).to_string())
    print("\nortak secilen adaylar:")
    print(pd.DataFrame(picks)[["info", "horizon", "model", "rule", "candidate", "plants_whose_own_choice_is_this",
                               "plants", "config"]].to_string(index=False))
    print("\nfark a-b (nRMSE puani; eksi = a daha iyi), a'nin kazandigi santral sayisi, p, Holm p:")
    for r in tests.itertuples():
        print(f"{r.info} h={r.horizon:<2} {r.family:<15} {r.a:<18} - {r.b:<14}: {r.mean_diff:+.3f} "
              f"[{r.mean_ci_lo:+.3f}, {r.mean_ci_hi:+.3f}]  {r.wins_a}/{r.n}  p={r.p:.3g}  p_holm={r.p_holm:.3g}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
