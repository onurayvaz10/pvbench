"""PVOutput: web sitesinden alinan gunlerin kayitlarini API'nin ham yanitiyla karsilastirir (Hakem 2.1 denetimi).

Girdi
-----
veri/ham/pvoutput_api_denetim/<sid>/<YYYYMMDD>.txt   API getstatus yaniti (bayt olarak saklandi)
veri/ham/pvoutput/<sid>/<YYYY-MM>.csv                 projede kullanilan kayitlar (siteden alinan gunler dahil)

Cikti
-----
veri/ham/pvoutput_api_denetim/karsilastirma.csv: santral-gun basina
  n_site, n_api, n_ortak                      kayit sayilari (zaman damgasina gore; ayni zamanin son kaydi)
  yalniz_site, yalniz_api                     yalniz bir kaynakta olan zamanlar
  site0_api_nan                               sitede enerji 0, API'de bos (NaN)  -> eksik verinin 0 yazilmasi
  site0_api_pozitif                           sitede 0, API'de pozitif
  enerji_esit, enerji_farkli                  ikisinde de sayi olan zamanlarda esit / farkli enerji
  guc_esit, guc_farkli                        ani guc (W) icin ayni sayim
Kullanim: python pvoutput_api_karsilastirma.py [--kok <proje>]
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]


def sayi(metin):
    try:
        x = float(metin)
    except (TypeError, ValueError):
        return math.nan
    return x


def kayitlari_ayristir(satirlar, tarih):
    """{'HH:MM': (enerji_wh, ani_guc_w)} ; ayni zaman birden cok kez varsa sonuncusu."""
    out = {}
    for satir in satirlar:
        alan = satir.strip().split(",")
        if len(alan) < 5 or alan[0] != tarih:
            continue
        out[alan[1]] = (sayi(alan[2]), sayi(alan[4]))
    return out


def gun_karsilastir(site, api):
    ortak = sorted(set(site) & set(api))
    r = {"n_site": len(site), "n_api": len(api), "n_ortak": len(ortak),
         "yalniz_site": len(set(site) - set(api)), "yalniz_api": len(set(api) - set(site)),
         "site0_api_nan": 0, "site0_api_pozitif": 0, "enerji_esit": 0, "enerji_farkli": 0,
         "guc_esit": 0, "guc_farkli": 0}
    for z in ortak:
        (es, gs), (ea, ga) = site[z], api[z]
        if es == 0 and math.isnan(ea):
            r["site0_api_nan"] += 1
        elif es == 0 and ea > 0:
            r["site0_api_pozitif"] += 1
        if not (math.isnan(es) or math.isnan(ea)):
            r["enerji_esit" if es == ea else "enerji_farkli"] += 1
        if not (math.isnan(gs) or math.isnan(ga)):
            r["guc_esit" if gs == ga else "guc_farkli"] += 1
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", type=Path, default=KOK)
    args = p.parse_args(argv)
    denetim = args.kok / "veri" / "ham" / "pvoutput_api_denetim"
    ham = args.kok / "veri" / "ham" / "pvoutput"
    satirlar = []
    with open(denetim / "ilerleme.csv", encoding="utf-8") as f:
        ilerleme = [r for r in csv.DictReader(f, delimiter=";") if r["durum"] == "ok"]
    ay_onbellek = {}
    for r in ilerleme:
        sid, tarih = r["sid"], r["tarih"]
        api_metin = (denetim / sid / f"{tarih}.txt").read_text(encoding="utf-8", errors="replace")
        api = kayitlari_ayristir(api_metin.split(";"), tarih)
        anahtar = (sid, tarih[:6])
        if anahtar not in ay_onbellek:
            yol = ham / sid / f"{tarih[:4]}-{tarih[4:6]}.csv"
            ay_onbellek[anahtar] = yol.read_text(encoding="utf-8", errors="replace").splitlines() if yol.exists() else []
        site = kayitlari_ayristir(ay_onbellek[anahtar], tarih)
        satirlar.append({"sid": sid, "tarih": tarih, **gun_karsilastir(site, api)})
    hedef = denetim / "karsilastirma.csv"
    with open(hedef, "w", encoding="utf-8", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()), delimiter=";")
        yazici.writeheader()
        yazici.writerows(satirlar)
    toplam = {k: sum(s[k] for s in satirlar) for k in satirlar[0] if k not in ("sid", "tarih")}
    print(f"{len(satirlar)} santral-gun -> {hedef}")
    print(toplam)
    print("site0_api_nan > 0 olan gun:", sum(s["site0_api_nan"] > 0 for s in satirlar),
          "| enerji_farkli > 0 olan gun:", sum(s["enerji_farkli"] > 0 for s in satirlar))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
