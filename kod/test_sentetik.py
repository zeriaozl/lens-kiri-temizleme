"""
Seçicinin her yolunu sentetik verilerle doğrular.
Temiz görüntüler: Qian2018_YagmurDamlasi/train/gt (gerçek fotoğraflar), küçültülmüş.
Kir ve engel, makalenin kendi görüntü oluşum modelleriyle eklenir:
    kir   : I = I0 * a + c * b                  (Denklem 5)
    engel : I_i = I0 * (alpha * k_i)            (Bölüm 5)

Çalıştırma:  python test_sentetik.py
"""
import glob
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOK)
from gu2009 import Girdi, Goruntu, plan_sec, calistir  # noqa: E402
from gu2009 import yontemler as Y  # noqa: E402

# Veri setleri proje içinde: veri_setleri/. Başka yerdeyse VERI_KLASORU ortam değişkeniyle verin.
VERI_KOK = os.environ.get("VERI_KLASORU",
                          os.path.join(KOK, "..", "veri_setleri"))
VERI = os.path.join(VERI_KOK, "Qian2018_YagmurDamlasi", "train", "gt")
H, W = 240, 360
rng = np.random.default_rng(0)

if len(glob.glob(os.path.join(VERI, "*"))) < 400:
    sys.exit("Bu test 400 temiz fotoğraf ister: Qian2018 veri setini indirip "
             f"{os.path.normpath(VERI)} klasörüne açın (bağlantı: veri_setleri/Qian2018_YagmurDamlasi/KAYNAK.txt).\n"
             "Uygulamanın kendisi için veri seti gerekmez.")


def temiz(i):
    yollar = sorted(glob.glob(os.path.join(VERI, "*")))
    im = Image.open(yollar[i]).convert("RGB").resize((W, H), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


def kir_deseni(seed=1, yogunluk=5):
    """Kir lekeleri -> optik kalınlık tau, alpha = exp(-tau), lens bulanıklığı k (Bölüm 4)."""
    r = np.random.default_rng(seed)
    tau = np.zeros((H, W), np.float32)
    for _ in range(yogunluk):
        cy, cx = r.uniform(0.15, 0.85) * H, r.uniform(0.15, 0.85) * W
        sy, sx = r.uniform(12, 30), r.uniform(12, 30)
        yy, xx = np.mgrid[0:H, 0:W]
        tau += r.uniform(0.5, 1.4) * np.exp(-(((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))
    alpha = np.exp(-tau)
    k = Y.pillbox_kernel(9)
    a = ndimage.convolve(alpha, k, mode="reflect")
    b = ndimage.convolve(0.35 * (1 - alpha), k, mode="reflect")          # f(alpha)
    return a[..., None].astype(np.float32), np.repeat(b[..., None], 3, 2).astype(np.float32)


def kirlet(I0, a, b, c=0.8):
    return np.clip(I0 * a + c * b, 0, 1).astype(np.float32)


def engel(periyot=14, kalinlik=5):
    """Panjur benzeri yatay şeritler: alpha = 0 şerit, 1 boşluk."""
    yy = np.arange(H)[:, None] % periyot
    return np.repeat((yy >= kalinlik).astype(np.float32), W, axis=1)


def G(x, f=None):
    return Goruntu(x, f_sayisi=f)


SONUCLAR = []


def kontrol(ad, girdi, beklenen, ref=None, girdi_img=None):
    t = time.time()
    plan = plan_sec(girdi)
    sonuc = calistir(girdi, plan)
    sure = time.time() - t
    ok = plan.kod == beklenen
    satir = f"[{'OK ' if ok else 'HATA'}] {ad:<38} seçilen={plan.kod:<14} beklenen={beklenen:<14} {sure:5.1f}s"
    if ref is not None:
        p0 = Y.psnr(girdi_img, ref)
        p1 = Y.psnr(sonuc.ciktilar[0], ref)
        satir += f"  PSNR {p0:5.2f} -> {p1:5.2f} dB"
        ok = ok and (p1 > p0 + 0.5)
    print(satir)
    SONUCLAR.append(ok)
    return plan, sonuc


if __name__ == "__main__":
    a, b = kir_deseni()

    # T1: tek görüntü, profil yok -> eksik bilgi (makalede tek-görüntü kör yöntem yok)
    I = temiz(3)
    kontrol("T1 tek görüntü, profil yok", Girdi([G(I)]), "eksik-bilgi")

    # T2: kalibrasyon desenleri -> 4.2 (a, b profili çıkar)
    desenler = []
    for s in range(8):
        xx = (np.arange(W)[None, :] + 4 * s) % 16
        pat = np.repeat(np.tile((xx < 8).astype(np.float32), (H, 1))[..., None], 3, 2)
        desenler.append(G(kirlet(pat * 0.9, a, b, c=0.6)))
    I0 = temiz(7)
    Ik = kirlet(I0, a, b, c=1.1)
    _, s42 = kontrol("T2 kalibrasyonlu (4.2)", Girdi([G(Ik)], kalibrasyon=desenler), "4.2", I0, Ik)
    profil = (s42.haritalar["a"], s42.haritalar["b"])

    # T3: aynı kirli kameranın YENİ tek fotoğrafı + kayıtlı profil -> profil
    I0 = temiz(9)
    Ik = kirlet(I0, a, b, c=0.7)
    kontrol("T3 tek görüntü + kirli profil", Girdi([G(Ik)], profil=profil), "profil", I0, Ik)

    # T3b: temiz lens profili -> temiz
    temiz_profil = (np.ones((H, W, 3), np.float32), np.zeros((H, W, 3), np.float32))
    kontrol("T3b tek görüntü + temiz profil", Girdi([G(temiz(11))], profil=temiz_profil), "temiz")

    # T4: aynı kirli kameradan 80 farklı sahne -> 4.3
    temizler = [temiz(i) for i in range(10, 90)]
    kirliler = [kirlet(x, a, b, c=rng.uniform(0.6, 1.2)) for x in temizler]
    kontrol("T4 koleksiyon 80 kare (4.3)", Girdi([G(x) for x in kirliler]), "4.3", temizler[0], kirliler[0])

    # T5: iki diyafram + bilinen yarıçap -> 5.1
    I0 = temiz(20)
    al = engel()
    r1, r2 = 3.0, 6.0                                  # f/5.6 ve f/2.8 -> r2 = 2 r1
    I1 = I0 * ndimage.convolve(al, Y.pillbox_kernel(r1), mode="wrap")[..., None]
    I2 = I0 * ndimage.convolve(al, Y.pillbox_kernel(r2), mode="wrap")[..., None]
    kontrol("T5 iki diyafram (5.1)", Girdi([G(I1, 5.6), G(I2, 2.8)], yaricaplar_px=[r1, r2]),
            "5.1", I0, I1)

    # T6: iki diyafram, yarıçap yok -> eksik bilgi
    kontrol("T6 iki diyafram, yarıçap yok", Girdi([G(I1, 5.6), G(I2, 2.8)]), "eksik-bilgi")

    # T7: üç diyafram, derinlik bilinmiyor -> 5.2
    r3 = 3.0 * 5.6 / 4.0
    I3 = I0 * ndimage.convolve(al, Y.pillbox_kernel(r3), mode="wrap")[..., None]
    kontrol("T7 üç diyafram (5.2)", Girdi([G(I1, 5.6), G(I3, 4.0), G(I2, 2.8)]), "5.2", I0, I1)

    # T8: tek görüntüde ince engel -> desteklenmiyor
    # (r=3 görüntüsü; çok bulanık r=6 görüntüsü dedektörün kaçırdığı türdendir, oran T9'da ölçülür)
    kontrol("T8 tek görüntü + panjur", Girdi([G(I1)]), "desteklenmiyor")

    # T9: Periyodik engel dedektörü - eşikler 100-160 numaralı fotoğraflarla ayarlandı,
    # burada AYRI bir küme (300-400) üzerinde yanlış alarm ve farklı engellerde yakalama ölçülür.
    from gu2009 import analiz as A
    from gu2009.secici import PERIYODIK_ESIK, PERIYODIK_PAY_ESIK
    def alarm(x):
        sk, pay = A.periyodik_engel_skoru(x)
        return sk > PERIYODIK_ESIK and pay > PERIYODIK_PAY_ESIK
    yanlis = sum(alarm(temiz(i)) for i in range(300, 400))
    yakalanan = toplam = 0
    for i in range(300, 330):
        for per, kal, r in ((14, 5, 3), (20, 6, 4), (12, 4, 3)):
            ob = ndimage.convolve(engel(per, kal), Y.pillbox_kernel(r), mode="wrap")[..., None]
            yakalanan += alarm(temiz(i) * ob)
            toplam += 1
    ok = yanlis <= 2
    print(f"[{'OK ' if ok else 'HATA'}] T9 periyodik dedektör (ayrı küme): 100 temiz fotoğrafta yanlış alarm {yanlis}, "
          f"engelli fotoğraflarda yakalama {yakalanan}/{toplam}")
    SONUCLAR.append(ok)

    print(f"\n{sum(SONUCLAR)}/{len(SONUCLAR)} test geçti")
    sys.exit(0 if all(SONUCLAR) else 1)
