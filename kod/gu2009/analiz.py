"""
Yöntem seçimi için görüntü analizleri.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import cv2
from PIL import Image, ExifTags
from scipy import ndimage

from .yontemler import to_float, to_gray, fit_smooth_ransac

_TAG = {v: k for k, v in ExifTags.TAGS.items()}


@dataclass
class Goruntu:
    """Yüklenmiş bir görüntü ve EXIF bilgisi."""
    veri: np.ndarray                 # float32 RGB [0,1]
    ad: str = ""
    f_sayisi: float | None = None    # EXIF FNumber (diyafram)
    odak_mm: float | None = None
    kamera: str | None = None
    meta: dict = field(default_factory=dict)


def goruntu_yukle(yol: str, max_kenar: int | None = None) -> Goruntu:
    pil = Image.open(yol)
    f_sayisi = odak = kamera = None
    try:
        exif = pil.getexif()
        sub = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        f = sub.get(_TAG["FNumber"]) or exif.get(_TAG["FNumber"])
        if f:
            f_sayisi = float(f)
        fl = sub.get(_TAG["FocalLength"]) or exif.get(_TAG["FocalLength"])
        if fl:
            odak = float(fl)
        kamera = exif.get(_TAG["Model"])
    except Exception:
        pass
    pil = pil.convert("RGB")
    if max_kenar and max(pil.size) > max_kenar:
        s = max_kenar / max(pil.size)
        pil = pil.resize((round(pil.width * s), round(pil.height * s)), Image.LANCZOS)
    return Goruntu(to_float(np.asarray(pil)), ad=yol, f_sayisi=f_sayisi, odak_mm=odak,
                   kamera=str(kamera) if kamera else None)


# --------------------------------------------------------------------------
def hizali_mi(imgs, max_kayma_px: float = 2.0, min_tepki: float = 0.15):
    """
    Görüntüler aynı sahnenin tripodla çekilmiş kareleri mi?  (Bölüm 5 için şart)
    Faz korelasyonu ile kayma ölçülür. Parlaklık farkı (diyafram/pozlama) etkisin diye
    her görüntü kendi ortalamasına normalize edilir.
    Dönüş: (hizalı_mı, [ (dy, dx, tepki), ... ])
    """
    if any(im.shape != imgs[0].shape for im in imgs):
        return False, []
    ref = to_gray(imgs[0])
    s = 512 / max(ref.shape)
    def prep(g):
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
        g = g / (g.mean() + 1e-6)
        return (g * np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))).astype(np.float32)
    r = prep(ref)
    sonuc, ok = [], True
    for im in imgs[1:]:
        (dx, dy), tepki = cv2.phaseCorrelate(r, prep(to_gray(im)))
        dx, dy = dx / min(s, 1), dy / min(s, 1)
        sonuc.append((float(dy), float(dx), float(tepki)))
        if np.hypot(dx, dy) > max_kayma_px or tepki < min_tepki:
            ok = False
    return ok, sonuc


def periyodik_engel_skoru(I) -> tuple[float, float]:
    """
    Tel örgü / panjur / perde gibi ince engeller, bulanık olsa bile görüntüde
    periyodik bir parlaklık modülasyonu yaratır -> Fourier güç spektrumunda DC dışında
    keskin, yalıtılmış bir tepe.
    Dönüş: (tepe_skoru, enerji_payi)
        tepe_skoru  = sqrt(en güçlü tepe gücü / bant medyanı)
        enerji_payi = en güçlü tepe gücü / banttaki toplam güç
    Tuğla, pencere sırası gibi düzenli sahne dokuları da yüksek tepe verebilir; enerji payı
    şartı bunları ayırmaya yardım eder ama tek görüntüden kesin ayrım mümkün değildir.
    """
    g = to_gray(I).astype(np.float32)
    s = 512 / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    norm = g / (ndimage.gaussian_filter(g, max(g.shape) / 20) + 1e-3) - 1.0   # aydınlatmayı çıkar
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    P = np.abs(np.fft.fftshift(np.fft.fft2(norm * win))) ** 2
    h, w = P.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rad = np.hypot(yy - h / 2, xx - w / 2)
    band = (rad > 4) & (rad < min(h, w) / 4)                                  # DC ve gürültü dışı
    vals = P[band]
    tepe = float(vals.max())
    return float(np.sqrt(tepe / (np.median(vals) + 1e-12))), float(tepe / (vals.sum() + 1e-12))


def aydinlatma_duzensiz_mi(I, kir_maskesi, oran_esik: float = 2.5) -> tuple[bool, float]:
    """
    Bölüm 4.3.1: Bazı kirli bölgeler parlak gökyüzünü, bazıları gölgeyi örtüyorsa
    saçılma sahneden bağımsız olmaz -> genişletilmiş model (w) gerekir.
    Kirli bileşenlerin arkasındaki (polinomla tahmin edilen) arka plan parlaklıklarının
    en büyük / en küçük oranına bakılır.
    """
    if kir_maskesi is None or kir_maskesi.sum() == 0:
        return False, 1.0
    g = to_gray(I)
    trend = fit_smooth_ransac(ndimage.gaussian_filter(g, max(g.shape) / 60))
    lab, n = ndimage.label(kir_maskesi > 0.5)
    if n == 0:
        return False, 1.0
    ort = ndimage.mean(trend, lab, index=np.arange(1, n + 1))
    ic_std = ndimage.standard_deviation(trend, lab, index=np.arange(1, n + 1))
    oran = float(max(ort) / max(min(ort), 1e-3))
    ic_oran = float(np.max((np.array(ort) + 2 * np.array(ic_std)) /
                           np.maximum(np.array(ort) - 2 * np.array(ic_std), 1e-3)))
    oran = max(oran, ic_oran)
    return oran > oran_esik, oran
