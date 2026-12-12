"""Hakem 2.3: tahmin anindan (origin) sonra okunan sayac degerleri.

PVOutput kayitlari 5-15 dakikalik sayac okumalaridir; saatlik guc, kayit araliklarinin enerjisi saatlere sureyle
orantili paylastirilarak kurulur (pvoutput.build_intervals, hourly_from_intervals).  Saat siniri bir kayit araligina
dustugunde, siniri iceren araligin enerjisi sinirdan SONRA okunan kayitla bilinir.  Tahmin anindaki son girdi
p(t), yani (t-1 h, t] saatinin gucudur.  Her test tahmini icin:
  pos      t'yi iceren (s < t < e) gecerli ve enerjisi pozitif bir kayit araligi var: p(t), t'den sonra okunan bir
           artisi icerir (dar tanim).
  origin   p(t)'nin degeri ya da gecerliligi t'den sonra bilinen bir bilgiye dayanir (genis tanim; sifir artisli
           araliklar, gunun ilk kaydindan onceki sifirlar ve son kayittan sonraki sifirlar dahil).
  window   24 saatlik girdi penceresinin herhangi bir saati icin ayni genis tanim.
Bilgi zamani her aralik icin pvoutput.build_intervals'in info_s sutunudur.  EPIAS santralinde saatlik uzlastirma
degerleri kullanildigindan hic isaret yoktur.

Her hucrede (S1/S2, h = 1/24) ana kosunun test tahminleri, isaretli tahminler cikarilarak yeniden puanlanir
(aglarda tohum ortalamasi) ve yontemlerin ortalama nRMSE'si ile sirasi tam kume ile karsilastirilir.

Cikti: ek_olcum_zamani_sayim.csv (santral x hucre sayimlari), ek_olcum_zamani_puan.csv (santral x yontem x kume),
       ek_olcum_zamani_ozet.csv (yontem ortalamalari ve siralari)
Kullanim:  python olcum_zamani.py <cikti> <sonuclar klasoru>
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pvbench import dataset, pvoutput  # noqa: E402

H = 3600.0
CELLS = [(1, "S1", "ana"), (24, "S1", "ana"), (1, "S2", "ana_icon"), (24, "S2", "ana_icon")]
SUBSETS = {"all": lambda f, d: np.ones(len(d), bool),
           "ex_pos": lambda f, d: ~f["pos"],
           "day": lambda f, d: d,
           "day_ex_pos": lambda f, d: d & ~f["pos"],
           "day_ex_origin": lambda f, d: d & ~f["origin"],
           "day_ex_window": lambda f, d: d & ~f["window"]}


def _labels(lo, hi, which):
    """Hour-label indices lo..hi of every selected interval, flattened, with the interval index."""
    count = np.where(which, np.maximum(hi - lo + 1, 0), 0)
    idx = np.repeat(np.arange(len(lo)), count)
    return idx, lo[idx] + (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count))


def hourly_flags(iv: pd.DataFrame) -> pd.DataFrame:
    """Per UTC hour label k (hour (k-1 h, k]): pos, origin, window flags and the lateness of the information."""
    s, e = iv["start"].to_numpy(), iv["end"].to_numpy()
    info = iv["info_s"].to_numpy(dtype=float)
    k0 = int(np.floor(s.min() / H))
    nk = int(np.ceil(e.max() / H)) - k0 + 2
    lo = (np.floor(s / H) + 1).astype(np.int64) - k0          # first label whose hour overlaps (s, e)
    hi = np.ceil(e / H).astype(np.int64) - k0                   # last label whose hour overlaps (s, e)
    inside = np.ceil(e / H).astype(np.int64) - 1 - k0           # last label k with k < e (s < k < e)
    latest = np.full(nk, -np.inf)
    idx, ks = _labels(lo, hi, np.ones(len(iv), bool))
    np.maximum.at(latest, ks, info[idx])
    positive = (iv["kind"].to_numpy() == "record") & iv["valid"].to_numpy(bool) & (iv["energy_wh"].to_numpy() > 0)
    pos = np.zeros(nk, bool)
    pos[_labels(lo, inside, positive)[1]] = True
    t = (np.arange(nk) + k0) * H
    origin = latest > t
    window = pd.Series(latest).rolling(24, min_periods=1).max().to_numpy() > t
    return pd.DataFrame({"pos": pos, "origin": origin, "window": window, "late_min": (latest - t) / 60.0},
                        index=pd.to_datetime(t, unit="s", utc=True))


def forecasts(folder: Path) -> dict:
    """model -> list of test forecasts (one per seed) in a pred folder."""
    out = {}
    for path in sorted(folder.glob("*_s*.npy")):
        m = re.fullmatch(r"(.+)_s(\d+)\.npy", path.name)
        if m:
            out.setdefault(m.group(1), []).append(np.load(path).astype(float))
    return out


def main():
    out, target = Path(sys.argv[1]), Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=True)
    plants = dataset.load_plants()
    counts, scores = [], []
    for no, plant in plants.iterrows():
        flags = None
        if plant["source"] == "pvoutput":
            _, iv = pvoutput.plant_intervals(dataset.RAW / "pvoutput" / plant["sid"], plant["tz"], plant["capacity_kw"],
                                             30.0, plant["lat"], plant["lon"], dataset.RAW / dataset.PVOUTPUT_AUDIT)
            flags = hourly_flags(iv)
            check = pvoutput.hourly_from_intervals(iv, plant["capacity_kw"])["power_kw"]
            table = dataset.load_table(no)["power_kw"]
            both = table.dropna().index.intersection(check.dropna().index)
            gap = float(np.abs(table[both] - check[both]).max()) if len(both) else 0.0
            assert gap < 1e-6, f"santral {no}: yeniden kurulan saatlik guc tablodan farkli ({gap} kW)"
        for h, info, folder in CELLS:
            d = out / folder / "pred" / f"{no:02d}_h{h}_{info}"
            if not (d / "target.parquet").exists():
                continue
            tgt = pd.read_parquet(d / "target.parquet")
            origins = tgt.index - pd.Timedelta(hours=h)
            if flags is None:
                f = {k: np.zeros(len(tgt), bool) for k in ("pos", "origin", "window")}
                late = np.full(len(tgt), np.nan)
            else:
                g = flags.reindex(origins)
                f = {k: g[k].fillna(False).to_numpy(bool) for k in ("pos", "origin", "window")}
                late = g["late_min"].to_numpy()
            day = tgt["daytime"].to_numpy(bool)
            row = {"plant": no, "name": plant["name"], "source": plant["source"], "horizon": h, "info": info,
                   "n_test": len(tgt), "n_day": int(day.sum())}
            for k, v in f.items():
                row[k] = int(v.sum())
                row[f"{k}_day"] = int((v & day).sum())
            row["pos_late_max_min"] = float(np.nanmax(late[f["pos"]])) if f["pos"].any() else 0.0
            counts.append(row)
            y = tgt["y"].to_numpy(dtype=float)
            for model, preds in forecasts(d).items():
                for subset, rule in SUBSETS.items():
                    mask = rule(f, day) & np.isfinite(y)
                    if not mask.any():
                        continue
                    values = [100 * np.sqrt(np.mean((p[mask] - y[mask]) ** 2)) for p in preds]
                    scores.append({"plant": no, "horizon": h, "info": info, "model": model, "subset": subset,
                                   "n": int(mask.sum()), "seeds": len(preds), "nrmse": float(np.mean(values))})
        print(no, plant["name"], "bitti", flush=True)

    counts = pd.DataFrame(counts)
    counts.to_csv(target / "ek_olcum_zamani_sayim.csv", index=False)
    scores = pd.DataFrame(scores)
    scores.to_csv(target / "ek_olcum_zamani_puan.csv", index=False)
    summary = scores.groupby(["info", "horizon", "subset", "model"]).agg(
        plants=("plant", "nunique"), nrmse_mean=("nrmse", "mean")).reset_index()
    summary["rank"] = summary.groupby(["info", "horizon", "subset"])["nrmse_mean"].rank(method="min")
    full = summary[summary["subset"] == "all"].set_index(["info", "horizon", "model"])["rank"]
    day = summary[summary["subset"] == "day"].set_index(["info", "horizon", "model"])["rank"]
    base = summary["subset"].map(lambda s: "day" if s.startswith("day") else "all")
    keys = list(zip(summary["info"], summary["horizon"], summary["model"]))
    summary["rank_change"] = [r - (day if b == "day" else full).get(k, np.nan)
                              for r, b, k in zip(summary["rank"], base, keys)]
    summary.to_csv(target / "ek_olcum_zamani_ozet.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["n_test", "n_day", "pos", "pos_day", "origin", "origin_day", "window", "window_day"]
    print(counts.groupby(["info", "horizon"])[cols].sum().to_string())
    print("\nen cok isaretli santraller (genis tanim, gunduz, S1 h=1):")
    c = counts[(counts["info"] == "S1") & (counts["horizon"] == 1)].sort_values("origin_day", ascending=False)
    print(c[["plant", "name", "n_day", "pos_day", "origin_day", "window_day", "pos_late_max_min"]].head(8).to_string(index=False))
    print("\nsira degisikligi (en buyuk mutlak deger, hucre ve kume basina):")
    print(summary.assign(abs_change=summary["rank_change"].abs()).groupby(["info", "horizon", "subset"])["abs_change"]
          .max().unstack("subset").to_string())


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
