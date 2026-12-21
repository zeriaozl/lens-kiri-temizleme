"""
Yüklenen resmi analiz edip uygun yöntemleri seçen ve çalıştıran katman.

Analiz : kir türü sınıflandırıcısı -> olasılıklar {damla, bugu, cizik, leke, yansima}
Yöntemler ve uygunlukları:
  hao    Hao 2019 (damla tespit + onarım)              uygunluk = p(damla) · (1 − 0.3 p(buğu))   (buğu da varsa He daha iyi)
  he     He 2022 (buğu + damla, FFA + IPA)              uygunluk = max(p(buğu), 0.7 p(damla))
  nafnet Choi 2025 SIDL kıyaslaması, NAFNet (lens kiri)  uygunluk = max(p(leke), p(çizik), 0.6 p(damla))
  lanet  Dong 2021 LANet (yalnızca cam yansıması)        uygunluk = p(yansıma)
         (önceki Li ve Cao 2025 modeli tüm yansıma testlerinde LANet'in gerisinde kaldığı için çıkarıldı)
  gu     Gu 2009: yalnızca kamera profili veya farklı diyaframlı ek çekimler verilirse
Uygunluğu eşiğin üstündeki her yöntemin demosu üretilir; kullanıcı aralarından seçer.
"""
from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

KOD = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, KOD)

from derin import ortak as O  # noqa: E402

ESIK_KIRLI = 0.5        # en yüksek olasılık bunun altındaysa "temiz görünüyor"
ESIK_DEMO = 0.3         # bu uygunluğun üstündeki yöntemlerin demosu üretilir
MAX_KENAR = 1280        # işlemeden önce küçültme (6 GB GPU için)

ETIKET_ADLARI = {"damla": "Yağmur / su damlası", "bugu": "Buğu / sis", "cizik": "Çizik / flare",
                 "leke": "Leke (toz, parmak izi)", "yansima": "Cam yansıması"}

YONTEMLER = [
    {"kod": "hao", "ad": "Hao 2019: Damla tespiti + onarım",
     "makale": "Hao ve ark. 2019 (2609.37870v1.pdf)", "veri": "Qian2018 (861 eşli görüntü)",
     "aciklama": "Önce damla maskesini bulur, sonra yalnızca damlalı bölgeyi onarır ve iyileştirir.",
     "uygunluk": lambda p: p["damla"] * (1 - 0.3 * p["bugu"])},
    {"kod": "he", "ad": "He 2022: Buğu + damla temizleme",
     "makale": "He ve ark. 2022 (2009.01466v2.pdf)", "veri": "He2022 (1248 bozuk görüntü)",
     "aciklama": "Maskesiz, uçtan uca onarım; IPA dikkati alçak frekanslı (buğulu) bölgelere odaklanır.",
     "uygunluk": lambda p: max(p["bugu"], 0.7 * p["damla"])},
    {"kod": "nafnet", "ad": "SIDL / NAFNet: Lens kiri onarımı",
     "makale": "Choi ve ark. 2025 (12883-ChoiS.pdf)", "veri": "SIDL (parmak izi, toz, çizik, su) + Wang2023",
     "aciklama": "Kirli telefon lensi görüntüleriyle eğitilmiş genel onarım ağı.",
     "uygunluk": lambda p: max(p["leke"], p["cizik"], 0.6 * p["damla"])},
    {"kod": "lanet", "ad": "Dong 2021 LANet: Cam yansıması kaldırma",
     "makale": "Dong ve ark. 2021 (LANet, ICCV)",
     "veri": "Berkeley + Nature + TintedGlass-RDT + OpenRR-5k gerçek çiftleri, Pascal VOC'tan sentetik yansımalar",
     "aciklama": "Yalnızca camdaki yansımaları kaldırır; Laplace özelliklerinden çıkarılan yansıma güven haritası, "
                 "3 adımlı tekrarlı ayrıştırmayı yönlendirir.",
     "uygunluk": lambda p: p.get("yansima", 0.0)},
]

_kilit = threading.Lock()
_modeller = {}


def _model(kod):
    if kod not in _modeller:
        if kod == "hao":
            from derin import hao as m
        elif kod == "he":
            from derin import he as m
        elif kod == "nafnet":
            from derin import nafnet as m
        elif kod == "lanet":
            from derin import lanet as m
        elif kod == "siniflandirici":
            from derin import siniflandirici as m
        else:
            raise KeyError(kod)
        _modeller[kod] = (m, m.yukle())
    return _modeller[kod]


def durum():
    """Hangi modeller eğitilmiş, değerlendirme raporu."""
    import json
    hazir = {}
    for kod, dosyalar in {"hao": ["hao_rdn", "hao_rrn", "hao_rfn"], "he": ["he"], "nafnet": ["nafnet"],
                          "lanet": ["lanet"], "siniflandirici": ["siniflandirici"]}.items():
        hazir[kod] = all(os.path.exists(os.path.join(O.AGIRLIK, f + ".pt")) for f in dosyalar)
    # NAFNet: Releases'taki ince ayarlı sürüm (nafnet_ince.pt) tek başına yeterli
    hazir["nafnet"] = hazir["nafnet"] or os.path.exists(os.path.join(O.AGIRLIK, "nafnet_ince.pt"))
    rapor = json.load(open(O.RAPOR, encoding="utf-8")) if os.path.exists(O.RAPOR) else {}
    return {"hazir": hazir, "rapor": rapor}


def _kucult(img):
    import cv2
    if max(img.shape[:2]) <= MAX_KENAR:
        return img
    s = MAX_KENAR / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def analiz_et(img):
    mod, m = _model("siniflandirici")
    if m is None:
        return None
    p = mod.tahmin(m, img)
    return {e: float(p[i]) for i, e in enumerate(mod.ETIKETLER)}


def gu_calistir(img, ekler, profil, fnum, yaricap):
    """Gu 2009 yolu: secici.py karar ağacı (profil -> Denklem 7-8; farklı diyaframlı çekimler -> 5.1 / 5.2)."""
    from gu2009 import Girdi, plan_sec, calistir, girdiyi_tamamla
    from gu2009.analiz import Goruntu
    import cv2
    H, W = img.shape[:2]
    boyutla = lambda x: x if x.shape[:2] == (H, W) else cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA)
    imgs = [Goruntu(img)] + [Goruntu(boyutla(e)) for e in ekler]          # hizalılık analizi aynı boyut ister
    if profil is not None:                                                  # profil haritaları da aynı ölçeğe
        a, b = profil
        a, b = boyutla(a.astype(np.float32)), boyutla(b.astype(np.float32))
        profil = (a if a.ndim == 3 else a[..., None], b if b.ndim == 3 else b[..., None].repeat(3, 2))
    girdi = girdiyi_tamamla(Girdi(imgs, None, fnum or None, yaricap or None, profil))
    plan = plan_sec(girdi)
    sonuc = calistir(girdi, plan)
    haritalar = {k: v for k, v in sonuc.haritalar.items() if k in ("a", "b", "beta") and isinstance(v, np.ndarray)}
    return plan, sonuc.ciktilar[0], haritalar


def isle(img, ekler=(), profil=None, fnum=None, yaricap=None, hepsi=False):
    img = _kucult(img)
    with _kilit:
        t0 = time.time()
        olas = analiz_et(img)
        if olas is None:
            karar = {"kirli": None, "metin": "Kir türü sınıflandırıcısı henüz eğitilmedi; hazır olan tüm yöntemler denendi."}
            uyg = {y["kod"]: 1.0 for y in YONTEMLER}
        else:
            enbuyuk = max(olas, key=olas.get)
            kirli = olas[enbuyuk] >= ESIK_KIRLI
            bulunan = sorted((e for e in olas if olas[e] >= ESIK_KIRLI), key=lambda e: -olas[e])
            if kirli:
                metin = "Bulunan bozulma: " + ", ".join(f"{ETIKET_ADLARI[e]} (%{100 * olas[e]:.0f})" for e in bulunan) + "."
            elif olas[enbuyuk] >= ESIK_DEMO:
                metin = (f"Belirsiz: hafif {ETIKET_ADLARI[enbuyuk].lower()} olabilir (%{100 * olas[enbuyuk]:.0f}); "
                         "uygun yöntemler yine de denendi.")
            else:
                metin = f"Belirgin bir kir bulunamadı (en yüksek olasılık %{100 * olas[enbuyuk]:.0f})."
            karar = {"kirli": bool(kirli), "metin": metin}
            uyg = {y["kod"]: float(y["uygunluk"](olas)) for y in YONTEMLER}

        cikti = []
        hazir = durum()["hazir"]
        sirali = sorted(YONTEMLER, key=lambda y: -uyg[y["kod"]])
        en_iyi = sirali[0]["kod"]
        for y in sirali:
            k = y["kod"]
            kayit = {kk: y[kk] for kk in ("kod", "ad", "makale", "veri", "aciklama")}
            kayit["uygunluk"] = round(uyg[k], 3)
            calissin = hepsi or uyg[k] >= ESIK_DEMO or (karar["kirli"] is not False and k == en_iyi)
            if not hazir[k]:
                kayit.update(durum="model_yok", gerekce="Model henüz eğitilmedi (kod/egit.py ile eğitilir).")
            elif not calissin:
                kayit.update(durum="uygun_degil", gerekce="Bu resim için uygunluk düşük.")
            else:
                t = time.time()
                mod, m = _model(k)
                out, har = mod.temizle(m, img)
                kayit.update(durum="hazir", sonuc=out, haritalar=har, sure_sn=round(time.time() - t, 2),
                             gerekce=f"Uygunluk %{100 * uyg[k]:.0f}.")
            cikti.append(kayit)

        if profil is not None or ekler:
            t = time.time()
            try:
                plan, out, har = gu_calistir(img, list(ekler), profil, fnum, yaricap)
                k = {"kod": "gu", "ad": f"Gu 2009: {plan.ad}", "makale": "Gu ve ark. 2009 (dirtylens.pdf)",
                     "veri": "Kalibrasyon / kamera profili / farklı diyaframlı çekimler",
                     "aciklama": "Fizik tabanlı model I = I0·a + c·b; bilgi uydurmadan piksel bazında geri kazanım.",
                     "uygunluk": 1.0, "gerekce": " ".join(plan.gerekce + plan.uyarilar)}
                if plan.kod in ("temiz", "desteklenmiyor", "eksik-bilgi"):
                    k.update(durum="uygun_degil")
                else:
                    k.update(durum="hazir", sonuc=out, haritalar=har, sure_sn=round(time.time() - t, 2))
            except Exception as e:                                   # noqa: BLE001
                k = {"kod": "gu", "ad": "Gu 2009", "makale": "Gu ve ark. 2009 (dirtylens.pdf)", "veri": "",
                     "aciklama": "", "uygunluk": 0, "durum": "uygun_degil", "gerekce": f"Çalıştırılamadı: {e}"}
            cikti.insert(0, k)

        return {"girdi": img, "olasiliklar": olas, "karar": karar, "yontemler": cikti,
                "toplam_sn": round(time.time() - t0, 2)}
