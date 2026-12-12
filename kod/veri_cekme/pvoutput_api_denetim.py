"""PVOutput API denetim cekimi: secilen santral-gunlerin ham yanitini oldugu gibi saklar.

Amac
----
Web sitesinden cekilen gunlerde site, API'de bos (NaN) olan enerji degerini "0" gosterebilir.
Bu betik, listede verilen (sid, yerel tarih) gunlerini API'nin `getstatus.jsp` servisinden yeniden
ceker ve yanit govdesini HIC DEGISTIRMEDEN (bayt olarak) saklar; boylece her gun icin API'nin
ham yaniti ile sitedan alinan kayit karsilastirilabilir. Mevcut ham dosyalara dokunmaz.

Girdi
-----
--liste : `sid;tarih` (tarih YYYYMMDD, sistemin yerel gunu) satirlari; ilk satir baslik.

Cikti (--hedef altinda)
-----------------------
<sid>/<YYYYMMDD>.txt      yanit govdesi, bayt olarak
ilerleme.csv              sid;tarih;durum;http_kodu;kayit_sayisi;bayt;zaman_utc
                          durum: ok | bos (400 "no status") | hata
Kaldigi yerden surer: ilerleme.csv'de ok/bos olan gunler atlanir.

Kimlik bilgileri pvoutput_cek.py ile aynidir (dosya yolu --kimlik ile verilir; icerigi yazdirilmaz).
Istek parametreleri ana cekimle aynidir: d=<tarih>, h=1, limit=288, asc=1, sid1=<sid>.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pvoutput_cek import GeciciHata, Istemci, KaliciHata, dosyaya_ekle, kimlik_bilgileri  # noqa: E402

KOK = Path(__file__).resolve().parents[2]
HEDEF = KOK / "veri" / "ham" / "pvoutput_api_denetim"


class KayitliOturum(requests.Session):
    """Son yaniti saklayan oturum (govdeyi bayt olarak kaydedebilmek icin)."""

    son = None

    def get(self, *args, **kwargs):
        yanit = super().get(*args, **kwargs)
        self.son = yanit
        return yanit


def simdi_utc():
    return f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%S}"


def liste_oku(yol):
    with open(yol, encoding="utf-8-sig", newline="") as f:
        okuyucu = csv.reader(f, delimiter=";")
        next(okuyucu, None)
        return [(s.strip(), t.strip()) for s, t, *_ in okuyucu if s.strip()]


def ilerleme_oku(yol):
    durum = {}
    if yol.exists():
        for alan in csv.reader(yol.read_text(encoding="utf-8", errors="replace").splitlines(), delimiter=";"):
            if len(alan) >= 3 and alan[0] != "sid":
                durum[(alan[0], alan[1])] = alan[2]
    return durum


def calistir(args, istemci=None):
    hedef = Path(args.hedef)
    hedef.mkdir(parents=True, exist_ok=True)
    ilerleme_yolu = hedef / "ilerleme.csv"
    if not ilerleme_yolu.exists():
        ilerleme_yolu.write_text("sid;tarih;durum;http_kodu;kayit_sayisi;bayt;zaman_utc\n", encoding="utf-8")
    durum = ilerleme_oku(ilerleme_yolu)
    gorevler = [g for g in liste_oku(args.liste) if durum.get(g) not in ("ok", "bos")]
    if args.azami:
        gorevler = gorevler[:args.azami]
    if istemci is None:
        anahtar, kimlik = kimlik_bilgileri(args.kimlik)
        if not anahtar or not kimlik:
            print("API anahtari bulunamadi (--kimlik).")
            return 2
        istemci = Istemci(anahtar, kimlik, oturum=KayitliOturum())
    print(f"Cekilecek santral-gun: {len(gorevler)}", flush=True)
    for sira, (sid, tarih) in enumerate(gorevler, 1):
        parametreler = {"d": tarih, "h": 1, "limit": 288, "asc": 1}
        if sid != istemci.basliklar["X-Pvoutput-SystemId"]:
            parametreler["sid1"] = sid
        try:
            kod, metin = istemci.istek("getstatus.jsp", parametreler)
        except GeciciHata as hata:
            dosyaya_ekle(ilerleme_yolu, f"{sid};{tarih};hata;;0;0;{simdi_utc()}\n")
            print(f"  HATA {sid} {tarih}: {hata}", flush=True)
            continue
        govde = istemci.oturum.son.content if getattr(istemci.oturum, "son", None) is not None else metin.encode()
        if kod == 200 and metin:
            yol = hedef / sid / f"{tarih}.txt"
            yol.parent.mkdir(parents=True, exist_ok=True)
            yol.write_bytes(govde)
            kayit = sum(1 for k in metin.split(";") if k.strip())
            sonuc = "ok"
        elif kod == 400 and "no status" in metin.lower():
            kayit, sonuc = 0, "bos"
        else:
            kayit, sonuc = 0, "hata"
            print(f"  HATA {sid} {tarih}: {kod} {metin[:100]}", flush=True)
        dosyaya_ekle(ilerleme_yolu, f"{sid};{tarih};{sonuc};{kod};{kayit};{len(govde)};{simdi_utc()}\n")
        if sira % 50 == 0 or sira == len(gorevler):
            print(f"  {sira}/{len(gorevler)}  son: {sid} {tarih}  kalan hak: {istemci.kalan}", flush=True)
    print("Tamamlandi.", flush=True)
    return 0


def ayristirici():
    p = argparse.ArgumentParser(description="PVOutput API denetim cekimi (ham yanit saklanir)")
    p.add_argument("--liste", required=True, help="sid;tarih listesi (CSV, baslikli)")
    p.add_argument("--hedef", default=str(HEDEF))
    p.add_argument("--kimlik", required=True, help="Kimlik dosyasinin yolu (icerigi yazdirilmaz)")
    p.add_argument("--azami", type=int, default=0)
    return p


def main(argv=None):
    for akis in (sys.stdout, sys.stderr):
        if hasattr(akis, "reconfigure"):
            akis.reconfigure(encoding="utf-8", errors="replace")
    args = ayristirici().parse_args(argv)
    try:
        return calistir(args)
    except KaliciHata as hata:
        print(f"Durduruldu - PVOutput istegi reddetti: {hata}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
