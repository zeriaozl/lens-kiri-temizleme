"""
Gu, Ramamoorthi, Belhumeur, Nayar (SIGGRAPH Asia 2009)
"Removing Image Artifacts Due to Dirty Camera Lenses and Thin Occluders"
makalesindeki yöntemlerin uygulaması.

Tüm görüntüler float32, [0, 1] aralığında, RGB (H, W, 3) veya gri (H, W).

Bölüm eşlemesi:
    4.2   estimate_ab_calibration  + estimate_c + remove_dirt
    4.3   estimate_ab_collection   + estimate_c + remove_dirt
    4.3.1 remove_dirt(..., w=...)                 (düzensiz aydınlatma)
    5.1   remove_occluder_two                     (iki diyafram, bilinen derinlik)
    5.2   remove_occluder_three                   (üç diyafram, bilinmeyen derinlik)
    6     fill_holes, suppress_noise              (sınırlamalar bölümündeki öneriler)

Kamera profili (save_profile / load_profile):
    Makaledeki iş akışı: a ve b bir kez (4.2 veya 4.3 ile) çıkarılır, sonra aynı
    kameranın her yeni fotoğrafı yalnızca Denklem 7-8 ile temizlenir.
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy import ndimage, optimize

EPS = 1e-6


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------
def to_float(img: np.ndarray) -> np.ndarray:
    """uint8/uint16 -> float32 [0,1]."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    return img.astype(np.float32)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)


def _per_channel(img: np.ndarray):
    """(H,W) veya (H,W,C) görüntüyü kanal listesi olarak döndürür."""
    return [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]


def _stack_like(chs, ref):
    return chs[0] if ref.ndim == 2 else np.stack(chs, axis=-1)


def gradient_magnitude(img2d: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(img2d)
    return np.sqrt(gx * gx + gy * gy)


def pillbox_kernel(radius: float, supersample: int = 8) -> np.ndarray:
    """Disk (pillbox) bulanıklık çekirdeği. Makale bu modeli Bölüm 5.1 ve 6'da öneriyor."""
    r = max(float(radius), 0.5)
    R = int(np.ceil(r))
    n = 2 * R + 1
    s = supersample
    coords = (np.arange(n * s) + 0.5) / s - (R + 0.5)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    inside = (xx * xx + yy * yy) <= r * r
    k = inside.reshape(n, s, n, s).mean(axis=(1, 3)).astype(np.float64)
    return (k / k.sum()).astype(np.float32)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-12 else 10.0 * np.log10(1.0 / mse)


# --------------------------------------------------------------------------
# Bölüm 4: Kirli lens modeli  I = I0 * a + c * b        (Denklem 5)
# --------------------------------------------------------------------------
def remove_dirt(I, a, b, c, w: float = 0.0):
    """
    Denklem 8  : I0 = (I - c*b) / a
    Denklem 13 : I0 = (I - c*b) / (a + w*b)      (Bölüm 4.3.1, düzensiz aydınlatma)
    c: kanal başına skaler (dizi) veya tek skaler.
    """
    c = np.asarray(c, dtype=np.float32)
    I0 = (I - c * b) / np.maximum(a + w * b, 0.02)
    return np.clip(I0, 0.0, 1.0).astype(np.float32)


def estimate_c(I, a, b, w: float = 0.0, c_max: float = 10.0, grid: int = 41):
    """
    Denklem 7: c* = argmin_c || grad I0(c) ||_1   (her renk kanalı ayrı)
    Önce kaba ızgara, sonra sınırlı skaler optimizasyon.
    """
    out = []
    for Ic, ac, bc in zip(_per_channel(I), _per_channel(np.broadcast_to(a, I.shape)),
                          _per_channel(np.broadcast_to(b, I.shape))):
        if float(bc.max()) < 1e-4:          # saçılma yok -> c'nin etkisi yok
            out.append(0.0)
            continue
        den = np.maximum(ac + w * bc, 0.02)

        def f(c):
            I0 = (Ic - c * bc) / den
            gy, gx = np.gradient(I0)
            return float(np.mean(np.abs(gx)) + np.mean(np.abs(gy)))

        cs = np.linspace(0.0, c_max, grid)
        vals = [f(c) for c in cs]
        i = int(np.argmin(vals))
        lo, hi = cs[max(i - 1, 0)], cs[min(i + 1, grid - 1)]
        res = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded",
                                       options={"xatol": 1e-3})
        out.append(float(res.x))
    return np.array(out, dtype=np.float32)


# --- 4.2: Kalibrasyonlu ----------------------------------------------------
def estimate_ab_calibration(calib_images):
    """
    Denklem 6: a = Imax - Imin ,  b = Imin
    calib_images: kaydırılmış siyah-beyaz desen (dama tahtası / şerit) fotoğrafları.
    Not: Beyaz kâğıt tam 1.0 parlaklıkta olmadığı için a, temiz bölgede ~1 olacak
    şekilde (99. yüzdelik) ölçeklenir; b de aynı oranla ölçeklenir.
    """
    stack = np.stack([to_float(im) for im in calib_images], axis=0)
    Imax, Imin = stack.max(axis=0), stack.min(axis=0)
    a = Imax - Imin
    scale = float(np.percentile(a, 99)) + EPS
    a = np.clip(a / scale, 0.02, 1.0)
    b = np.clip(Imin / scale, 0.0, None)
    return a.astype(np.float32), b.astype(np.float32)


# --- 4.3: Kalibrasyonsuz (çok kare) -----------------------------------------
def _poly_terms(h, w, ys=None, xs=None, order=3):
    """sum_{i,j<=3} a_ij x^i y^j ; x,y [-1,1] normalize koordinat (Bölüm 4.3)."""
    if ys is None:
        ys, xs = np.mgrid[0:h, 0:w]
    y = 2.0 * ys / max(h - 1, 1) - 1.0
    x = 2.0 * xs / max(w - 1, 1) - 1.0
    cols = [(x ** i) * (y ** j) for i in range(order + 1) for j in range(order + 1)]
    return np.stack([c.ravel() for c in cols], axis=1)


def fit_smooth_ransac(img2d, init_mask=None, max_iter: int = 200, tol: float = 0.10,
                      step: int = 4):
    """
    Bölüm 4.3: Ortalama görüntüyü 3. derece 2B polinomla, RANSAC tarzı yinelemeli
    uydurma. İlk adımda değeri en yüksek %50 piksel; sonra artığı piksel değerinin
    %10'u içinde kalanlar 'inlier'. Kirli pikseller 'outlier' olarak dışarıda kalır.
    Hız için her `step` pikselden biri kullanılır; sonuç tam çözünürlükte döner.
    """
    h, w = img2d.shape
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    v = img2d[::step, ::step].ravel().astype(np.float64)
    A = _poly_terms(h, w, ys, xs)
    if init_mask is None:
        mask = v >= np.median(v)
    else:
        mask = init_mask[::step, ::step].ravel().astype(bool)
    coef = None
    for _ in range(max_iter):
        if mask.sum() < A.shape[1] * 3:
            break
        coef, *_ = np.linalg.lstsq(A[mask], v[mask], rcond=None)
        pred = A @ coef
        new = np.abs(v - pred) <= tol * np.maximum(np.abs(v), 1e-3)
        if np.array_equal(new, mask):
            break
        mask = new
    if coef is None:
        return np.full_like(img2d, float(np.mean(v)))
    full = (_poly_terms(h, w) @ coef).reshape(h, w)
    return np.maximum(full, 1e-4).astype(np.float32)


def estimate_ab_collection(images):
    """
    Denklem 9-11 (aynı kirli kamerayla çekilmiş çok sayıda kare):
        Avg(|grad I|) ~ Avg(|grad I0|) * a
        Avg(I)        ~ Avg(I0) * a + c_ort * b
        a = Avg(|grad I|) / Avg(|grad I0|) ,  b = Avg(I) - Avg(I0) * a
    Avg(I0) ve Avg(|grad I0|) polinom + RANSAC ile tahmin edilir.
    """
    imgs = [to_float(im) for im in images]
    shape = imgs[0].shape
    if any(im.shape != shape for im in imgs):
        raise ValueError("4.3 için tüm kareler aynı boyutta olmalı.")
    avgI = np.mean(imgs, axis=0)
    avgG = np.mean([_stack_like([gradient_magnitude(ch) for ch in _per_channel(im)], im)
                    for im in imgs], axis=0)
    a_chs, b_chs = [], []
    for Ic, Gc in zip(_per_channel(avgI), _per_channel(avgG)):
        fitI = fit_smooth_ransac(Ic)
        fitG = fit_smooth_ransac(Gc)
        a = np.clip(Gc / fitG, 0.02, 1.0)
        a = ndimage.gaussian_filter(a, 2.0)                 # kir bulanık -> a pürüzsüz
        b = np.clip(ndimage.gaussian_filter(Ic - fitI * a, 2.0), 0.0, None)
        a_chs.append(a)
        b_chs.append(b)
    return _stack_like(a_chs, avgI).astype(np.float32), _stack_like(b_chs, avgI).astype(np.float32)


# --- Kamera profili ---------------------------------------------------------
def save_profile(path, a, b):
    """Bölüm 4.2: 'a ve b bir kez tahmin edilir, sonra artefaktlar tek görüntüyle
    kaldırılabilir.' Tahmin edilen haritaları kamera profili olarak saklar."""
    np.savez_compressed(path, a=a.astype(np.float32), b=b.astype(np.float32))


def load_profile(path):
    d = np.load(path)
    return d["a"], d["b"]


# --------------------------------------------------------------------------
# Bölüm 5: İnce engeller   I_i = I0 * (alpha * k_i)    (I_alpha ~ 0 varsayımı)
# --------------------------------------------------------------------------
def _psf2otf(k, shape):
    pad = np.zeros(shape, dtype=np.float64)
    kh, kw = k.shape
    pad[:kh, :kw] = k
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.rfft2(pad)


def relative_kernel_otf(k1, k2, shape, lam: float = 0.01):
    """
    Denklem 14:  beta * k = F^-1( F*(k1) F(k2) / (F*(k1) F(k1) + lambda) * F(beta) )
    k'yı açıkça hesaplamadan, beta = alpha*k1 iken beta*k = alpha*k2 olacak şekilde.
    Dönüş: k'nın OTF'si (rfft2 uzayında) ve merkez değeri k_c.
    """
    K1 = _psf2otf(k1, shape)
    K2 = _psf2otf(k2, shape)
    K = np.conj(K1) * K2 / (np.abs(K1) ** 2 + lam)
    kc = float(np.fft.irfft2(K, s=shape)[0, 0])
    return K, kc


def remove_occluder_two(I1, I2, k1, k2, iters: int = 20, lam: float = 0.01,
                        beta_min: float = 0.02, return_history: bool = False):
    """
    Bölüm 5.1 - Bilinen derinlik, iki farklı diyafram:
        I1 = I0 * beta ,  I2 = I0 * (beta * k) ,  beta = alpha * k1
    Jacobi ön koşullandırıcılı sabit nokta iterasyonu (Denklem 15):
        beta~(i+1) = (1-w) beta(i) + w (I1/I2) (beta(i) * k),  w = (1 - k_c I1/I2)^-1
    Yakınsama için yalnızca hatası azalan pikseller güncellenir (Denklem 16):
        Err(beta) = ||I1 - I0 beta||^2 + ||I2 - I0 (beta*k)||^2 ,  I0 = I1 / beta
    beta tek kanallı (engel gri kabul edilir), I0 = I1 / beta her renk kanalına uygulanır.
    """
    I1 = to_float(I1)
    I2 = to_float(I2)
    g1 = to_gray(I1).astype(np.float64) + 1e-4
    g2 = to_gray(I2).astype(np.float64) + 1e-4

    p = 2 * max(k1.shape[0], k2.shape[0])               # dairesel konvolüsyon kenar etkisi
    g1p = np.pad(g1, p, mode="reflect")
    g2p = np.pad(g2, p, mode="reflect")
    shape = g1p.shape
    K, kc = relative_kernel_otf(k1, k2, shape, lam)

    def conv(x):
        return np.fft.irfft2(np.fft.rfft2(x) * K, s=shape)

    r = np.clip(g1p / g2p, 0.0, 10.0)
    den = 1.0 - r * kc
    den = np.where(np.abs(den) < 0.05, np.where(den < 0, -0.05, 0.05), den)
    w = 1.0 / den

    def err(beta, bk):
        return (g2p - (g1p / beta) * bk) ** 2       # I1 - I0*beta terimi I0 = I1/beta ile sıfır

    beta = np.ones(shape)
    bk = conv(beta)
    e = err(beta, bk)
    history = [float(e[p:-p, p:-p].mean())]
    best_beta, best_err = beta, history[0]
    for _ in range(iters):
        cand = (1.0 - w) * beta + w * r * bk                       # Denklem 15
        cand = np.clip(cand, beta_min, 1.0)
        e_c = err(cand, conv(cand))
        beta = np.where(e_c < e, cand, beta)                       # Denklem 16
        bk = conv(beta)
        e = err(beta, bk)
        history.append(float(e[p:-p, p:-p].mean()))
        # Piksel bazlı kabul, komşu piksellerin beta*k değerini de değiştirdiği için
        # toplam hata uzun iterasyonda yeniden artabiliyor: toplam hatası en düşük beta saklanır.
        if history[-1] < best_err:
            best_beta, best_err = beta, history[-1]

    beta = best_beta[p:-p, p:-p].astype(np.float32)
    I0 = I1 / np.maximum(beta, beta_min)[..., None] if I1.ndim == 3 else I1 / np.maximum(beta, beta_min)
    I0 = np.clip(I0, 0.0, 1.0).astype(np.float32)
    if return_history:
        return I0, beta, history
    return I0, beta


def remove_occluder_three(I1, I2, I3, fnumbers, r_max_range=(1.0, 25.0), n_scales: int = 14,
                          grid: int = 3, iters_search: int = 8, iters_final: int = 20,
                          lam: float = 0.01):
    """
    Bölüm 5.2 - Bilinmeyen derinlik, üç diyafram.
    Engel bulanıklık yarıçapı diyafram çapıyla orantılıdır: r_i = s / N_i  (N: f-sayısı).
    Bilinmeyen ölçek s, blok blok (örtüşmeli) 1B aramayla bulunur:
        s* = argmin_s || I3 - I0^(I1,I2,s) * < beta^(I1,I2,s), k3(s) > ||
    Sonra her blok kendi s* değeriyle 5.1 yöntemiyle çözülür ve bloklar yumuşak
    ağırlıklarla birleştirilir. Makalede 12x12 blok, 1/3 örtüşme; burada `grid` x `grid`.
    """
    Is = [to_float(I1), to_float(I2), to_float(I3)]
    N = np.asarray(fnumbers, dtype=np.float64)
    h, w = Is[0].shape[:2]
    r_maxs = np.geomspace(r_max_range[0], r_max_range[1], n_scales)
    s_values = r_maxs * N.min()

    step_y, step_x = h / grid, w / grid
    bh, bw = int(np.ceil(step_y * 1.5)), int(np.ceil(step_x * 1.5))
    acc = np.zeros(Is[0].shape, np.float64)
    acc_beta = np.zeros((h, w), np.float64)
    wsum = np.zeros((h, w), np.float64)
    s_map = np.zeros((grid, grid))

    for by in range(grid):
        for bx in range(grid):
            cy, cx = (by + 0.5) * step_y, (bx + 0.5) * step_x
            y0, x0 = int(max(0, cy - bh / 2)), int(max(0, cx - bw / 2))
            y1, x1 = int(min(h, y0 + bh)), int(min(w, x0 + bw))
            B = [im[y0:y1, x0:x1] for im in Is]
            g3 = to_gray(B[2]).astype(np.float64)

            best_s, best_e = s_values[0], np.inf
            for s in s_values:
                ks = [pillbox_kernel(s / n) for n in N]
                I0h, bh_ = remove_occluder_two(B[0], B[1], ks[0], ks[1], iters_search, lam)
                p = 2 * max(ks[0].shape[0], ks[2].shape[0])
                bpad = np.pad(bh_.astype(np.float64), p, mode="reflect")
                K3, _ = relative_kernel_otf(ks[0], ks[2], bpad.shape, lam)
                bk3 = np.fft.irfft2(np.fft.rfft2(bpad) * K3, s=bpad.shape)[p:-p, p:-p]
                e = float(np.mean((g3 - to_gray(I0h) * bk3) ** 2))
                if e < best_e:
                    best_e, best_s = e, s
            s_map[by, bx] = best_s

            ks = [pillbox_kernel(best_s / n) for n in N]
            I0b, betab = remove_occluder_two(B[0], B[1], ks[0], ks[1], iters_final, lam)
            wy = np.hanning(y1 - y0 + 2)[1:-1]
            wx = np.hanning(x1 - x0 + 2)[1:-1]
            wb = np.outer(wy, wx) + 1e-3
            acc[y0:y1, x0:x1] += I0b * (wb[..., None] if I0b.ndim == 3 else wb)
            acc_beta[y0:y1, x0:x1] += betab * wb
            wsum[y0:y1, x0:x1] += wb

    I0 = acc / (wsum[..., None] if acc.ndim == 3 else wsum)
    beta = acc_beta / wsum
    return np.clip(I0, 0, 1).astype(np.float32), beta.astype(np.float32), s_map


# --------------------------------------------------------------------------
# Bölüm 6: Sınırlamalar bölümündeki öneriler
# --------------------------------------------------------------------------
def fill_holes(I0, hole_mask, radius: int = 5):
    """Tamamen kapalı bölgeler (a~0 veya beta~0) piksel bazında geri kazanılamaz;
    makale bunlar için inpainting öneriyor. OpenCV Telea inpainting."""
    if not hole_mask.any():
        return I0
    u8 = (np.clip(I0, 0, 1) * 255).astype(np.uint8)
    m = (hole_mask > 0).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    out = cv2.inpaint(u8, m, radius, cv2.INPAINT_TELEA)
    return out.astype(np.float32) / 255.0


def suppress_noise(I0, a, max_strength: float = 1.0):
    """I0 = (I - c b)/a gürültüyü 1/a kat büyütür. Makale sonradan bilateral filtre
    öneriyor. Filtre yalnızca a'nın küçük olduğu yerlerde, 1/a ile orantılı karıştırılır."""
    a2 = a[..., 0] if a.ndim == 3 else a
    amp = np.clip((1.0 / np.maximum(a2, 0.05) - 1.0) / 2.0, 0.0, max_strength)
    if float(amp.max()) < 1e-3:
        return I0
    filt = cv2.bilateralFilter(I0.astype(np.float32), d=7, sigmaColor=0.06, sigmaSpace=3)
    wgt = amp[..., None] if I0.ndim == 3 else amp
    return (I0 * (1 - wgt) + filt * wgt).astype(np.float32)
