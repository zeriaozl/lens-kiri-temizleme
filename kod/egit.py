"""
Modelleri sırayla eğitir. Her model zaman bütçelidir, düzenli kaydeder ve yarıda kesilirse
aynı komutla kaldığı yerden devam eder; bitmiş modeller atlanır.

  python egit.py                    hepsi: hao, he, nafnet, siniflandirici
  python egit.py hao he             yalnızca seçilenler
  python egit.py nafnet_ince siniflandirici   (Wang yön düzeltmesinden sonra; siniflandirici.pt önce silinir)
  python egit.py licao              Li ve Cao 2025 (yalnızca cam yansıması, TintedGlass-RDT), 90 dk
  python egit.py lanet              Dong ve ark. 2021 LANet (cam yansıması; hazır ağırlıklardan ince ayar), 90 dk
  python egit.py --deneme           her model ~20 sn (agirliklar_deneme/ klasörüne, kod sınaması için)

Varsayılan süreler (dakika): hao 25+35+15, he 120, nafnet 150, siniflandirici 20  (~6 saat)
Ağırlıklar ve değerlendirme raporu: kod/derin/agirliklar/
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SIRA = ["hao", "he", "nafnet", "siniflandirici"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modeller", nargs="*", default=SIRA)
    ap.add_argument("--deneme", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    from derin import ortak as O
    if a.deneme:
        O.AGIRLIK = os.path.join(O.KOK, "agirliklar_deneme")
        O.RAPOR = os.path.join(O.AGIRLIK, "rapor.json")
    k = 0.33 if a.deneme else 1.0                        # deneme: dakika yerine ~20 saniye

    os.makedirs(O.AGIRLIK, exist_ok=True)                 # çıktı hem ekrana hem günlük dosyasına
    gunluk = open(os.path.join(O.AGIRLIK, "egitim_gunlugu.txt"), "a", encoding="utf-8")

    class Cift:
        def __init__(self, a): self.a = a
        def write(self, s): self.a.write(s); gunluk.write(s); gunluk.flush()
        def flush(self): self.a.flush()
    sys.stdout = Cift(sys.stdout)
    print(f"\n##### eğitim başladı {time.strftime('%Y-%m-%d %H:%M')} modeller: {a.modeller}", flush=True)

    for ad in a.modeller:
        t = time.time()
        print(f"\n===== {ad} =====", flush=True)
        if ad == "hao":
            from derin import hao
            hao.egit(25 * k / (25 if a.deneme else 1), 35 * k / (35 if a.deneme else 1),
                     15 * k / (15 if a.deneme else 1), workers=a.workers)
        elif ad == "he":
            from derin import he
            he.egit(120 * k / (120 if a.deneme else 1), workers=a.workers)
        elif ad == "nafnet":
            from derin import nafnet
            nafnet.egit(150 * k / (150 if a.deneme else 1), workers=a.workers)
        elif ad == "nafnet_ince":
            from derin import nafnet
            nafnet.ince_ayar(40 * k / (40 if a.deneme else 1), workers=a.workers)
        elif ad == "licao":
            from derin import licao
            licao.egit(90 * k / (90 if a.deneme else 1), workers=a.workers)
        elif ad == "lanet":
            from derin import lanet
            lanet.egit(90 * k / (90 if a.deneme else 1), workers=a.workers)
        elif ad == "siniflandirici":
            from derin import siniflandirici
            siniflandirici.egit(20 * k / (20 if a.deneme else 1), workers=a.workers)
        else:
            print(f"Bilinmeyen model: {ad}")
            continue
        print(f"===== {ad} tamam ({(time.time() - t) / 60:.1f} dk) =====", flush=True)


if __name__ == "__main__":
    main()
