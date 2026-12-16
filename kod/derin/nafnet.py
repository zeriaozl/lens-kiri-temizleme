"""
Choi et al. 2025 (SIDL) kıyaslamasındaki NAFNet (Chen et al. 2022).
Makale her kir türü için ayrı model eğitiyor; burada tek model tüm türleri öğrenir
(parmak izi, toz, çizik, su, karışık, temiz film) ve Wang 2023 çizik koruyucu verisi eklenir.
Kayıp: NAFNet'in -PSNR kaybı. Değerlendirme SIDL doğrulama setinde (test setinin temiz eşleri yok).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ortak as O


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.w, self.b, self.eps = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c)), eps

    def forward(self, x):
        x32 = x.float()
        m = x32.mean(1, keepdim=True)
        v = (x32 - m).pow(2).mean(1, keepdim=True)
        y = (x32 - m) / torch.sqrt(v + self.eps)
        return (y * self.w.view(1, -1, 1, 1) + self.b.view(1, -1, 1, 1)).to(x.dtype)


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, 1)
        return a * b


class NAFBlok(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = LayerNorm2d(c), LayerNorm2d(c)
        self.c1 = nn.Conv2d(c, 2 * c, 1)
        self.dw = nn.Conv2d(2 * c, 2 * c, 3, 1, 1, groups=2 * c)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.c3 = nn.Conv2d(c, c, 1)
        self.f1, self.f2 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        y = self.sg(self.dw(self.c1(self.n1(x))))
        x = x + self.beta * self.c3(y * self.sca(y))
        return x + self.gamma * self.f2(self.sg(self.f1(self.n2(x))))


class NAFNet(nn.Module):
    """Orijinal NAFNet-32: enc [2,2,4,8], orta 12. Süre ve 6 GB için küçültüldü: enc [1,1,2,4], orta 6."""
    def __init__(self, c=32, enc=(1, 1, 2, 4), orta=6, dec=(1, 1, 1, 1)):
        super().__init__()
        self.giris, self.cikis = nn.Conv2d(3, c, 3, 1, 1), nn.Conv2d(c, 3, 3, 1, 1)
        self.enc, self.down, self.up, self.dec = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        ch = c
        for n in enc:
            self.enc.append(nn.Sequential(*[NAFBlok(ch) for _ in range(n)]))
            self.down.append(nn.Conv2d(ch, 2 * ch, 2, 2))
            ch *= 2
        self.orta = nn.Sequential(*[NAFBlok(ch) for _ in range(orta)])
        for n in dec:
            self.up.append(nn.Sequential(nn.Conv2d(ch, 2 * ch, 1), nn.PixelShuffle(2)))
            ch //= 2
            self.dec.append(nn.Sequential(*[NAFBlok(ch) for _ in range(n)]))

    def forward(self, x):
        H, W = x.shape[-2:]
        k = 2 ** len(self.enc)
        xp = F.pad(x, (0, (k - W % k) % k, 0, (k - H % k) % k), mode="reflect")
        h, atla = self.giris(xp), []
        for e, d in zip(self.enc, self.down):
            h = e(h)
            atla.append(h)
            h = d(h)
        h = self.orta(h)
        for u, d, a in zip(self.up, self.dec, atla[::-1]):
            h = d(u(h) + a)
        return (xp + self.cikis(h))[..., :H, :W]


def _adim(m, b):
    y = m(b["kirli"]).float()
    mse = ((y - b["temiz"]) ** 2).mean(dim=(1, 2, 3))
    return 10 * torch.log10(mse + 1e-8).mean()                   # -PSNR


def egit(sure=150, workers=4):
    sidl_tr, val = O.sidl_bolumleri()
    if not O.sidl_ciftleri("train"):
        print("[nafnet] SIDL train/ henüz yok: doğrulama seti sahneye göre bölündü "
              f"({len(sidl_tr)} eğitim / {len(val)} ayrılmış çift).", flush=True)
    sidl = [(c[0], c[1]) for c in sidl_tr]
    wang = O.wang_ciftleri("train")
    ciftler = sidl + wang * max(1, len(sidl) // (8 * max(len(wang), 1)))   # Wang ~%11 ağırlık
    veri = O.CiftVeri(ciftler, kirp=224, parca=2)                 # 256 px 6 GB GPU için fazla sınırda
    O.egit("nafnet", NAFNet(), veri, _adim, sure, 1e-3, 8, lr_min=1e-7, betas=(0.9, 0.9), workers=workers)
    _degerlendir(val)


def _veri():
    sidl_tr, val = O.sidl_bolumleri()
    sidl = [(c[0], c[1]) for c in sidl_tr]
    wang = O.wang_ciftleri("train")
    ciftler = sidl + wang * max(1, len(sidl) // (8 * max(len(wang), 1)))   # Wang ~%11 ağırlık
    return O.CiftVeri(ciftler, kirp=224, parca=2), val


def _degerlendir(val):
    model = yukle()
    for tur in O.SIDL_TURLER:
        O.degerlendir(f"nafnet_sidl_val_{tur}", lambda a: temizle(model, a)[0],
                      [c for c in val if c[2] == tur], n=40)
    O.degerlendir("nafnet_wang_test", lambda a: temizle(model, a)[0], O.wang_ciftleri("test"), n=60)


def ince_ayar(sure=40, workers=4):
    """İlk eğitimde Wang train çiftleri ters yöndeydi (bkz. ortak.wang_ciftleri). Bitmiş 'nafnet'
    ağırlıklarından başlayıp düzeltilmiş veriyle kısa bir ek eğitim: 'nafnet_ince'."""
    veri, val = _veri()
    model = O.agirlik_yukle(NAFNet(), "nafnet")
    O.egit("nafnet_ince", model, veri, _adim, sure, 2e-4, 8, lr_min=1e-7, betas=(0.9, 0.9), workers=workers)
    _degerlendir(val)


def yukle():
    """Varsa ince ayarlı ağırlık, yoksa ilk eğitim."""
    import os
    ad = "nafnet_ince" if os.path.exists(os.path.join(O.AGIRLIK, "nafnet_ince.pt")) else "nafnet"
    return O.agirlik_yukle(NAFNet(), ad)


@torch.no_grad()
def temizle(model, img):
    x = O.tensor(img)[None].to(O.CIHAZ)
    with torch.autocast("cuda", dtype=torch.float16, enabled=O.CIHAZ == "cuda"):
        y = model(x)
    return O.numpy_(y[0]), {}
