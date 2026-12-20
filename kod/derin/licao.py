"""
Li ve Cao 2025, "Seeing through Unclear Glass: Occlusion Removal with One Shot" (arXiv 2509.01033).

Makaledeki yapı:
  - Birincil dal: çok ölçekli U-Net; ölçekler arası özellik aktarımı (kaba ölçeğin kod çözücü
    özellikleri ince ölçeğin kodlayıcısına verilir) ve artık öğrenme. Çıkış: temiz görüntü.
  - Yardımcı dal (öz-denetimli): kirli görüntünün kendisini yeniden oluşturur. Ağırlıkların çoğu
    paylaşılır ve birincil dalın çıktısı yardımcı dala verilir; bu yüzden test anında yalnızca
    yardımcı kayıpla yapılan güncelleme birincil dalı da uyarlar.
  - Örtme dikkat maskesi: yardımcı daldan birincil dala aktarılır, ağı kirli bölgeye odaklar.
  - Kayıp: L = 0.8 L_P + 0.2 L_A, her biri 0.9 MS-SSIM + 0.1 G·L1.
  - Test anında uyarlama: her görüntü için yardımcı kayıpla 6 gradyan adımı, lr 6e-6.
  - Pikseller [-1, 1], LeakyReLU (eğim 0.1), Adam (beta1 0.5).

Makalenin ek materyalindeki katman ayrıntılarına erişilemediğinden kanal sayıları ve blok sayıları
burada seçilmiştir. Yardımcı dal, makalenin görüntü oluşum modeline (Denklem 1, I = α·Is + (1-α)·Io)
dayanır: maske M ve örtücü katmanı A tahmin edilir, kirli görüntü I^d = (1 - M)·I^c + M·A
biçiminde yeniden oluşturulur. Bu projede yöntem yalnızca cam yansımalarını kaldırmak için kullanılır: model TintedGlass-RDT
(renkli araç camı yansımaları; 713 gerçek + 9061 sentetik çift) ile eğitilir. Maske M yansımanın
baskın olduğu bölgeyi, A ise yansıma katmanını temsil eder.
"""
from __future__ import annotations

import copy
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ortak as O

OLCEK = 3            # 1, 1/2, 1/4
KANAL = (32, 64, 128)


def _akt():
    return nn.LeakyReLU(0.1, inplace=True)


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.g = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), _akt(), nn.Conv2d(c, c, 3, 1, 1))

    def forward(self, x):
        return x + self.g(x)


def _bloklar(c, n=3):
    return nn.Sequential(*[Res(c) for _ in range(n)])


class LiCao(nn.Module):
    """Tüm ölçekler aynı ağırlıkları kullanır (ölçek-yinelemeli yapı)."""

    def __init__(self, k=KANAL):
        super().__init__()
        c1, c2, c3 = k
        self.giris = nn.Sequential(nn.Conv2d(6, c1, 5, 1, 2), _akt())
        self.e1 = _bloklar(c1)
        self.d12 = nn.Sequential(nn.Conv2d(c1, c2, 3, 2, 1), _akt())
        self.yinele = nn.Conv2d(c2, c2, 1)             # kaba ölçekten gelen kod çözücü özelliği
        self.e2 = _bloklar(c2)
        self.d23 = nn.Sequential(nn.Conv2d(c2, c3, 3, 2, 1), _akt())
        self.e3 = _bloklar(c3)
        self.u32 = nn.Sequential(nn.ConvTranspose2d(c3, c2, 4, 2, 1), _akt())
        self.c2 = _bloklar(c2)
        self.u21 = nn.Sequential(nn.ConvTranspose2d(c2, c1, 4, 2, 1), _akt())
        self.c1 = _bloklar(c1)
        # yardımcı dal (θa): örtme maskesi ve örtücü katmanı
        self.maske = nn.Sequential(nn.Conv2d(c1, c1, 3, 1, 1), _akt(), nn.Conv2d(c1, 1, 3, 1, 1))
        self.ortucu = nn.Sequential(nn.Conv2d(c1, c1, 3, 1, 1), _akt(), nn.Conv2d(c1, 3, 3, 1, 1))
        # birincil dal (θp): maskeyle ağırlıklanmış özelliklerden artık
        self.birincil = nn.Sequential(nn.Conv2d(c1, c1, 3, 1, 1), _akt(), nn.Conv2d(c1, 3, 3, 1, 1))

    def _olcek(self, x, onceki, yineleme):
        h1 = self.e1(self.giris(torch.cat([x, onceki], 1)))
        h2 = self.d12(h1)
        if yineleme is not None:
            h2 = h2 + self.yinele(yineleme)
        h2 = self.e2(h2)
        h3 = self.e3(self.d23(h2))
        g2 = self.c2(self.u32(h3) + h2)
        g1 = self.c1(self.u21(g2) + h1)
        m = torch.sigmoid(self.maske(g1))
        a = torch.tanh(self.ortucu(g1))
        temiz = (x + self.birincil(g1 * (1 + m))).clamp(-1, 1)
        yeniden = (1 - m) * temiz + m * a
        return temiz, yeniden, m, g2

    def forward(self, x):
        """x: [-1, 1]. Çıkış: ölçek başına (temiz, yeniden, maske) listesi, en ince ölçek sonda."""
        H, W = x.shape[-2:]
        k = 4 * 2 ** (OLCEK - 1)
        xp = F.pad(x, (0, (k - W % k) % k, 0, (k - H % k) % k), mode="reflect")
        cikti, onceki, yineleme = [], None, None
        for s in reversed(range(OLCEK)):
            xs = xp if s == 0 else F.interpolate(xp, scale_factor=0.5 ** s, mode="bilinear", align_corners=False)
            if onceki is None:
                onceki = xs
            else:
                onceki = F.interpolate(onceki, size=xs.shape[-2:], mode="bilinear", align_corners=False)
                yineleme = F.interpolate(yineleme, size=(xs.shape[-2] // 2, xs.shape[-1] // 2),
                                         mode="bilinear", align_corners=False)
            temiz, yeniden, m, g2 = self._olcek(xs, onceki, yineleme)
            cikti.append((temiz, yeniden, m))
            onceki, yineleme = temiz, g2
        t, y, m = cikti[-1]
        cikti[-1] = (t[..., :H, :W], y[..., :H, :W], m[..., :H, :W])
        return cikti


# ------------------------------------------------------------------ kayıp
_MSSSIM = None


def _gauss(sigma=1.5, k=11):
    x = torch.arange(k, dtype=torch.float32) - k // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())
    return (g[:, None] * g[None, :])[None, None]


_G = _gauss()


def kayip_ms(y, t):
    """0.9 (1 - MS-SSIM) + 0.1 G·L1. y, t: [0, 1] aralığında, float32."""
    global _MSSSIM
    if _MSSSIM is None:
        from pytorch_msssim import MS_SSIM
        _MSSSIM = MS_SSIM(data_range=1.0, channel=3, size_average=True)
    with torch.autocast("cuda", enabled=False):          # MS-SSIM fp16'da kararsız
        y, t = y.float(), t.float()
        l1 = (y - t).abs().mean(1, keepdim=True)
        gl1 = F.conv2d(l1, _G.to(y.device), padding=_G.shape[-1] // 2).mean()
        if min(y.shape[-2:]) <= 160:                     # MS-SSIM 5 ölçek için kenar > 160 ister
            return gl1
        return 0.9 * (1 - _MSSSIM(y, t)) + 0.1 * gl1


def _01(x):
    return (x + 1) / 2


def _adim(m, b):
    x, t = b["kirli"] * 2 - 1, b["temiz"]
    cikti = m(x)
    temiz, yeniden, _ = [c.float() for c in cikti[-1]]
    lp = kayip_ms(_01(temiz).clamp(0, 1), t)
    la = kayip_ms(_01(yeniden).clamp(0, 1), b["kirli"])
    # kaba ölçekler için ek L1 (ölçek-yinelemeli ağlarda olağan çok ölçekli denetim)
    kaba = 0
    for temiz_s, yeniden_s, _ in cikti[:-1]:
        ts = F.interpolate(t, size=temiz_s.shape[-2:], mode="bilinear", align_corners=False)
        ks = F.interpolate(b["kirli"], size=temiz_s.shape[-2:], mode="bilinear", align_corners=False)
        kaba = kaba + 0.8 * (_01(temiz_s.float()) - ts).abs().mean() + 0.2 * (_01(yeniden_s.float()) - ks).abs().mean()
    return 0.8 * lp + 0.2 * la + 0.25 * kaba


# ------------------------------------------------------------------ veri ve eğitim
YANSIMA = os.path.join(O.VERI, "TintedGlass_RDT_2026")
GERCEK = ["rdt_1020", "rdt_1019split", "rdt_1026"]
OPENRR = os.path.join(O.VERI, "OpenRR5k_2026")


def _sahne(ad):
    return next((p for p in ad.replace(".png", "").split("__") if p.startswith("VID_")), None)


def yansima_ciftleri():
    """TintedGlass-RDT (renkli araç camı yansımaları). Gerçek eşli çiftler: (yansımalı I, temiz T)."""
    out = []
    for d in GERCEK:
        k = os.path.join(YANSIMA, "train", d)
        out += [(os.path.join(k, "I", f), os.path.join(k, "T", f)) for f in sorted(os.listdir(os.path.join(k, "I")))]
    return out


def yansima_sentetik():
    """rdt_0915: I = alpha·T + R + gürültü ile üretilmiş 448×448 çiftler; s0001_l030.png -> T/s0001.png."""
    k = os.path.join(YANSIMA, "train", "rdt_0915")
    T = set(os.listdir(os.path.join(k, "T")))
    out = []
    for f in sorted(os.listdir(os.path.join(k, "I"))):
        t = f.split("_")[0] + ".png"
        if t in T:
            out.append((os.path.join(k, "I", f), os.path.join(k, "T", t)))
    return out


def openrr_ciftleri(bolum="train"):
    """OpenRR-5k (gerçek dünyada çekilmiş çeşitli yansımalar): train 5000, val 300 çift (blended, transmission)."""
    k = os.path.join(OPENRR, bolum)
    return [(os.path.join(k, "blended", f), os.path.join(k, "transmission", f))
            for f in sorted(os.listdir(os.path.join(k, "blended")))
            if os.path.exists(os.path.join(k, "transmission", f))]


def yansima_test():
    """Eğitimde hiç geçmeyen sahneler: real_pair_1019 (15 sahnenin 12'si) ve real_pair_0917 (13'ün 11'i)."""
    egitim = {_sahne(c[0]) for c in yansima_ciftleri()}
    k = os.path.join(YANSIMA, "test", "real_pair_1019")
    t1019 = [(os.path.join(k, "I", f), os.path.join(k, "T", f)) for f in sorted(os.listdir(os.path.join(k, "I")))
             if f[:-4] not in egitim]
    k = os.path.join(YANSIMA, "test", "real_pair_0917")
    t0917 = [(os.path.join(k, d, "I.png"), os.path.join(k, d, "T.png")) for d in sorted(os.listdir(k))
             if d.startswith("VID_") and d not in egitim and os.path.exists(os.path.join(k, d, "T.png"))]
    return {"yansima_1019": t1019, "yansima_0917": t0917, "yansima_openrr": openrr_ciftleri("val")}


def _veri():
    """Yalnızca cam yansıması: TintedGlass gerçek çiftleri 6 kez tekrarlanır; TintedGlass sentetik çiftleri
    ve OpenRR-5k'nın çeşitli sahnelerden 5000 gerçek çifti birer kez kullanılır."""
    gercek, sentetik, openrr = yansima_ciftleri(), yansima_sentetik(), openrr_ciftleri("train")
    return O.CiftVeri(gercek * 6 + sentetik + openrr, kirp=256, parca=2, max_kenar=720), None


def egit(sure=90, workers=4):
    veri, _ = _veri()
    O.egit("licao", LiCao(), veri, _adim, sure, 1e-4, 16, lr_min=1e-6, betas=(0.5, 0.999), workers=workers)
    degerlendir()


def yukle():
    return O.agirlik_yukle(LiCao(), "licao")


# ------------------------------------------------------------------ çıkarım
@torch.no_grad()
def _ileri(model, img):
    x = O.tensor(img)[None].to(O.CIHAZ) * 2 - 1
    with torch.autocast("cuda", dtype=torch.float16, enabled=O.CIHAZ == "cuda"):
        temiz, _, m = model(x)[-1]
    return O.numpy_(_01(temiz[0].float())), m[0, 0].float().cpu().numpy()


def uyarla(model, img, adim=6, lr=6e-6, max_kenar=512):
    """Test anında uyarlama: modelin bir kopyası, bu görüntünün kendi yeniden oluşturma kaybıyla
    `adim` kez güncellenir (etiket gerekmez). Bellek için görüntü en fazla `max_kenar` piksele
    küçültülerek kullanılır. Asıl model değişmez."""
    import cv2
    m = copy.deepcopy(model).train()
    opt = torch.optim.Adam(m.parameters(), lr=lr, betas=(0.5, 0.999))
    kucuk = img
    if max(img.shape[:2]) > max_kenar:
        s = max_kenar / max(img.shape[:2])
        kucuk = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    x01 = O.tensor(kucuk)[None].to(O.CIHAZ)
    with torch.enable_grad():                            # değerlendirme no_grad içinde çağrılabilir
        _uyarla_adimlar(m, opt, x01, adim)
    return m.eval()


def _uyarla_adimlar(m, opt, x01, adim):
    for _ in range(adim):
        with torch.autocast("cuda", dtype=torch.float16, enabled=O.CIHAZ == "cuda"):
            _, yeniden, _ = m(x01 * 2 - 1)[-1]
        la = kayip_ms(_01(yeniden.float()).clamp(0, 1), x01)
        opt.zero_grad(set_to_none=True)
        la.backward()
        opt.step()


def temizle(model, img, tta=False):
    """Test anında uyarlama (tta) ortalamada PSNR'ı biraz düşürdüğü için varsayılan kapalıdır.
    Çıkış: (temiz görüntü, {"yansıma maskesi": yardımcı dalın dikkat maskesi})."""
    m = uyarla(model, img) if tta else model
    y, maske = _ileri(m, img)
    return y, {"yansıma maskesi": maske}


def degerlendir(n=40):
    """Eğitimde görülmemiş sahnelerde, test anında uyarlama olmadan ve uyarlama ile PSNR."""
    model = yukle()
    for ad, ciftler in yansima_test().items():
        O.degerlendir(f"licao_{ad}", lambda a: temizle(model, a, tta=False)[0], ciftler, n=len(ciftler), max_kenar=720)
        O.degerlendir(f"licao_tta_{ad}", lambda a: temizle(model, a, tta=True)[0], ciftler, n=len(ciftler), max_kenar=720)
