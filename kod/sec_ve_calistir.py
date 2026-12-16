"""
Komut satırı: görüntü(ler)e bakıp Gu et al. (2009) yöntemlerinden uygun olanı seçer ve uygular.

Örnekler:
  python sec_ve_calistir.py foto.jpg
  python sec_ve_calistir.py f56.jpg f28.jpg --yaricap 3            (5.1; r2 f-sayılarından)
  python sec_ve_calistir.py f56.jpg f28.jpg --fnum 5.6 2.8 --yaricap 3 6
  python sec_ve_calistir.py a.jpg b.jpg c.jpg --fnum 11 8 5.6      (5.2)
  python sec_ve_calistir.py kare_*.jpg --profil-kaydet kamera.npz   (4.3 koleksiyon, profili sakla)
  python sec_ve_calistir.py foto.jpg --kalibrasyon desen/ --profil-kaydet kamera.npz   (4.2)
  python sec_ve_calistir.py yeni_foto.jpg --profil kamera.npz        (tek görüntü, kayıtlı profille)
  python sec_ve_calistir.py foto.jpg --sadece-plan
"""
import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gu2009 import Girdi, goruntu_yukle, plan_sec, calistir, girdiyi_tamamla  # noqa: E402
from gu2009.yontemler import save_profile, load_profile  # noqa: E402


def kaydet(img, yol):
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim == 2:
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) if a.max() > 1.0 else a
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(yol)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("goruntuler", nargs="+")
    ap.add_argument("--kalibrasyon", help="desen fotoğraflarının klasörü (Bölüm 4.2)")
    ap.add_argument("--fnum", nargs="+", type=float, help="f-sayıları (EXIF yoksa)")
    ap.add_argument("--yaricap", nargs="+", type=float, help="engel bulanıklık yarıçapı px: r1 [r2]")
    ap.add_argument("--profil", help="kayıtlı kamera profili (.npz: a, b)")
    ap.add_argument("--profil-kaydet", help="4.2/4.3 ile çıkarılan a, b haritalarını bu dosyaya kaydet")
    ap.add_argument("--max-kenar", type=int, default=1600, help="işlemeden önce küçültme sınırı")
    ap.add_argument("--cikti", default="cikti")
    ap.add_argument("--sadece-plan", action="store_true")
    a = ap.parse_args()

    yollar = [p for g in a.goruntuler for p in sorted(glob.glob(g))] or a.goruntuler
    imgs = [goruntu_yukle(p, a.max_kenar) for p in yollar]
    kal = None
    if a.kalibrasyon:
        kal = [goruntu_yukle(p, a.max_kenar) for p in sorted(glob.glob(os.path.join(a.kalibrasyon, "*")))
               if p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))]
    profil = load_profile(a.profil) if a.profil else None
    girdi = girdiyi_tamamla(Girdi(imgs, kal, a.fnum, a.yaricap, profil))

    plan = plan_sec(girdi)
    print(plan)
    if a.sadece_plan:
        return
    sonuc = calistir(girdi, plan)
    os.makedirs(a.cikti, exist_ok=True)
    for yol, out in zip(yollar, sonuc.ciktilar):
        ad = os.path.splitext(os.path.basename(yol))[0]
        kaydet(out, os.path.join(a.cikti, f"{ad}_temiz.png"))
    if a.profil_kaydet and "a" in sonuc.haritalar and plan.kod in ("4.2", "4.3"):
        save_profile(a.profil_kaydet, sonuc.haritalar["a"], sonuc.haritalar["b"])
        print(f"Kamera profili kaydedildi: {os.path.abspath(a.profil_kaydet)}")
    for k in ("a", "b", "beta", "maske"):
        if k in sonuc.haritalar:
            kaydet(sonuc.haritalar[k], os.path.join(a.cikti, f"harita_{k}.png"))
    print(f"\nÇıktılar: {os.path.abspath(a.cikti)}")


if __name__ == "__main__":
    main()
