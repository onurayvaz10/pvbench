"""EPIAS kaydinin denetimi (olculen santral): bos deger, eksik ve yinelenen saat, onceki cekimle fark, gercek zamanli
uretimle uyumsuzluk (kural 5) ve gun ortasinda sifir uretim.

Kaynaklar: veri/ham/epias_denetim (ham JSON yanitlari saklanarak yeniden cekilen kayit; saatlik tablolar bunu kullanir)
ve karsilastirma icin veri/ham/epias (onceki cekim).  Saatler Turkiye saatiyle (UTC+3) saat baslangicina gore
etiketlidir.
  bos deger          uzlastirma serisinde bos ya da sayi olmayan deger (ham yanitlardan donusturulen CSV'de)
  degisen saat       onceki cekimdeki degerden farkli olan (ya da yalniz birinde bos olan) saat
  uyumsuz saat       gunes ufkun ustundeyken uzlastirma ile gercek zamanli uretim kurulu gucun %5'inden fazla ayrisir;
                     boyle iki ya da daha fazla saati olan gunun gunesli saatlerinin hepsi eksik sayilir (kural 5,
                     dataset.quality_flags; "kural 5 ile eksik" sutunu bu saatlerin toplamidir)
  gun ortasi         yerel 10:00-14:00 arasinda baslayan bes saat
  dogrulanmis sifir  gun ortasinda hem uzlastirma hem gercek zamanli uretimin sifir oldugu saat
Gecerli kalan sifir gun ortasi saatleri ve bunlarin test donemindeki sayisi ayrica verilir.

Cikti: <sonuclar>/ek_epias_denetimi.csv (santral basina bir satir) ve ek_epias_sifir_gunler.csv (gun basina sifir saat)
Kullanim:  python epias_denetimi.py <sonuclar klasoru>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pvbench import dataset, epias, features  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def changed_hours(new: pd.Series, old: pd.Series) -> tuple[int, int]:
    """Hours present in both retrievals, and those whose value differs (a blank in only one of them counts)."""
    common = new.index.intersection(old.index)
    a, b = new.reindex(common), old.reindex(common)
    differs = ((a - b).abs() > 1e-9) | (a.isna() != b.isna())
    return len(common), int(differs.sum())


def mismatch(no: int, plant, new_path: Path, realtime_path: Path) -> dict:
    """Rule 5 on the rebuilt hourly table: mismatch hours, days with two or more, and all hours set missing."""
    table = dataset.load_table(no)
    hourly = epias.hourly_power(new_path, plant["capacity_kw"], realtime_path).reindex(table.index)
    frame = table[["elev", "elev_max"]].join(hourly[["power_kw", "power_inst_kw"]])
    cap = plant["capacity_kw"]
    sun_up = (frame["elev_max"] > 0).to_numpy()
    hour = (frame["power_kw"].notna() & frame["power_inst_kw"].notna()).to_numpy() & sun_up & \
        ((frame["power_kw"] - frame["power_inst_kw"]).abs() > dataset.MISMATCH_SHARE * cap).to_numpy()
    per_day = pd.Series(hour).groupby(dataset._local_day(frame.index, plant["tz"])).sum()
    flags = dataset.quality_flags(frame, cap, "epias", plant["tz"])
    return {"mismatch_hours": int(hour.sum()), "mismatch_days": int((per_day >= dataset.MISMATCH_DAY_HOURS).sum()),
            "mismatch_hours_missing": int(flags["mismatch"].sum())}


def main():
    target = Path(sys.argv[1])
    plants = dataset.load_plants()
    rows, days = [], []
    for no, plant in plants[plants["source"] == "epias"].iterrows():
        new_path = dataset.RAW / dataset.EPIAS / "uevm" / f"{plant['sid']}.csv"
        old_path = dataset.RAW / "epias" / "uevm" / f"{plant['sid']}.csv"
        realtime_path = dataset.RAW / dataset.EPIAS / "gercek_zamanli" / f"{plant['sid']}.csv"
        raw = pd.read_csv(new_path, dtype=str)
        time = pd.to_datetime(raw["zaman_tr"], utc=True)
        solar = pd.to_numeric(raw["gunes"], errors="coerce")
        grid = pd.date_range(time.min(), time.max(), freq="h")
        local_hour = (time + pd.Timedelta(hours=3)).dt.hour
        midday = local_hour.between(10, 14)
        zero = midday & (solar == 0)
        realtime = epias.read_uevm(realtime_path)                 # MWh by hour start (UTC)
        confirmed = zero & (realtime.reindex(time.dt.floor("h")).to_numpy() == 0)
        table = dataset.load_table(no)
        periods = features.protocol(table, no)
        label = time + pd.Timedelta(hours=1)                     # hour-end label of the hourly tables
        in_test = (label > periods["test_start"]) & (label <= periods["test_end"])   # split limits are UTC timestamps
        valid = table["p"].reindex(pd.DatetimeIndex(label[zero])).notna()
        local_day = (time + pd.Timedelta(hours=3)).dt.date
        per_day = pd.DataFrame({"zero": zero, "confirmed": confirmed}).groupby(local_day).sum()
        per_day = per_day[per_day["zero"] > 0]
        compared, changed = changed_hours(epias.read_uevm(new_path), epias.read_uevm(old_path))
        rows.append({"no": no, "name": plant["name"], "first_hour": str(time.min()), "last_hour": str(time.max()),
                     "hours": len(raw), "blank_values": int(solar.isna().sum()), "missing_hours": len(grid) - time.nunique(),
                     "duplicated_hours": int(time.duplicated().sum()), "hours_compared": compared,
                     "changed_hours": changed, **mismatch(no, plant, new_path, realtime_path),
                     "midday_hours": int(midday.sum()), "midday_zero_hours": int(zero.sum()),
                     "midday_zero_hours_confirmed": int(np.sum(confirmed)), "midday_zero_days": len(per_day),
                     "midday_zero_hours_kept_as_valid": int(valid.sum()),
                     "midday_zero_hours_in_test": int((zero & in_test).sum())})
        for day, r in per_day.iterrows():
            days.append({"no": no, "local_day": str(day), "weekday": pd.Timestamp(day).day_name(),
                         "zero_hours": int(r["zero"]), "confirmed_zero_hours": int(r["confirmed"])})
    pd.DataFrame(rows).to_csv(target / "ek_epias_denetimi.csv", index=False)
    pd.DataFrame(days).to_csv(target / "ek_epias_sifir_gunler.csv", index=False)
    print(pd.DataFrame(rows).T.to_string())
    print(pd.DataFrame(days).to_string(index=False))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
