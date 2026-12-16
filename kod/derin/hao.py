"""
Hao et al. 2019 - "Learning From Synthetic Photorealistic Raindrop for Single Image Raindrop Removal"
Üç alt ağ: RDN (damla tespiti) -> 3RN (damla bölgesi onarımı, RGB + kenar girdisi) -> RFN (iyileştirme).
Eğitim: Qian2018 eşli verisi; maske |damlalı - temiz| > 30 (makalenin gerçek veri için yaptığı gibi).
Makaleden: 100x100 kırpma, batch 32, Adam lr 1e-3 -> 1e-4, damla pikseline 20x ağırlık,
RFN kaybı 0.3(1-SSIM) + 0.7 L1, iki aşamalı eğitim, genişletilmiş maske.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim

from . import ortak as O


def kenar(x):
    """E(x,y) = 1/4 * sum_c (|R(x,y)-R(x+1,y)| + |R(x,y)-R(x-1,y)| + |R(x,y)-R(x,y+1)| + |R(x,y)-R(x,y-1)|)"""
    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    c = p[..., 1:-1, 1:-1]
    e = (c - p[..., 1:-1, 2:]).abs() + (c - p[..., 1:-1, :-2]).abs() + \
        (c - p[..., 2:, 1:-1]).abs() + (c - p[..., :-2, 1:-1]).abs()
    return e.sum(1, keepdim=True) / 4


class Bottleneck(nn.Module):
    """1x1 (256->64), 3x3, 1x1 (64->256)."""
    def __init__(self, C=256, c=64):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(C, c, 1), nn.ReLU(True), nn.Conv2d(c, c, 3, 1, 1),
                               nn.ReLU(True), nn.Conv2d(c, C, 1))

    def forward(self, x):
        return F.relu(x + self.f(x))


class HaoAg(nn.Module):
    """5 konv + n bottleneck residual blok, yalnızca bir kez 2x küçültme.
    RDN: HaoAg(3, 1, 6)  (çıkış logit)   3RN: HaoAg(4, 3, 8)  (çıkış artık / residual)"""
    def __init__(self, giris, cikis, n_blok):
        super().__init__()
        self.bas = nn.Sequential(nn.Conv2d(giris, 64, 3, 1, 1), nn.ReLU(True),
                                 nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(True),
                                 nn.Conv2d(64, 256, 1), nn.ReLU(True))
        self.govde = nn.Sequential(*[Bottleneck() for _ in range(n_blok)])
        self.son = nn.Sequential(nn.ConvTranspose2d(256, 64, 4, 2, 1), nn.ReLU(True),
                                 nn.Conv2d(64, cikis, 3, 1, 1))

    def forward(self, x):
        return self.son(self.govde(self.bas(x)))[..., :x.shape[-2], :x.shape[-1]]


class RRN(nn.Module):
    def __init__(self):
        super().__init__()
        self.ag = HaoAg(4, 3, 8)

    def forward(self, x):
        return x + self.ag(torch.cat([x, kenar(x)], 1))


class RFN(nn.Module):
    """2 konv + 2 residual blok."""
    def __init__(self, c=64):
        super().__init__()
        self.a = nn.Conv2d(3, c, 3, 1, 1)
        self.r = nn.ModuleList([nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.ReLU(True),
                                              nn.Conv2d(c, c, 3, 1, 1)) for _ in range(2)])
        self.b = nn.Conv2d(c, 3, 3, 1, 1)

    def forward(self, x):
        h = F.relu(self.a(x))
        for blok in self.r:
            h = F.relu(h + blok(h))
        return x + self.b(h)


class HaoTam(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdn, self.rrn, self.rfn = HaoAg(3, 1, 6), RRN(), RFN()

    def forward(self, O_, genislet=7, esik=0.5):
        p = torch.sigmoid(self.rdn(O_))
        M = (p > esik).float()
        M = F.max_pool2d(M, genislet, 1, genislet // 2)          # genişletilmiş maske
        I = self.rrn(O_)
        return self.rfn(M * I + (1 - M) * O_).clamp(0, 1), M, p


# ------------------------------------------------------------------ eğitim
def _rdn_adim(m, b):
    logit = m(b["kirli"]).float()
    return F.binary_cross_entropy_with_logits(logit, b["maske"])


def _rrn_adim(m, b):
    y = m(b["kirli"]).float()
    return ((1 + 19 * b["maske"]) * (y - b["temiz"]).abs()).mean()   # damla pikseli 20, diğer 1


def egit(sure_rdn=25, sure_rrn=35, sure_rfn=15, workers=4):
    ciftler = O.qian_ciftleri("train")
    veri = O.CiftVeri(ciftler, kirp=100, parca=8, maske=True)
    rdn = O.egit("hao_rdn", HaoAg(3, 1, 6), veri, _rdn_adim, sure_rdn, 1e-3, 32, lr_min=1e-4, workers=workers)
    rrn = O.egit("hao_rrn", RRN(), veri, _rrn_adim, sure_rrn, 1e-3, 32, lr_min=1e-4, workers=workers)
    rdn.eval(); rrn.eval()
    for p in list(rdn.parameters()) + list(rrn.parameters()):
        p.requires_grad = False

    def rfn_adim(m, b):
        with torch.no_grad():
            M = (torch.sigmoid(rdn(b["kirli"])) > 0.5).float()
            M = F.max_pool2d(M, 7, 1, 3)
            I = rrn(b["kirli"])
            B = M * I + (1 - M) * b["kirli"]
        y = m(B).float()
        with torch.autocast("cuda", enabled=False):
            return 0.3 * (1 - ssim(y.clamp(0, 1), b["temiz"], data_range=1)) + 0.7 * F.l1_loss(y, b["temiz"])

    O.egit("hao_rfn", RFN(), veri, rfn_adim, sure_rfn, 1e-3, 32, lr_min=1e-4, workers=workers)
    model = yukle()
    O.degerlendir("hao", lambda a: temizle(model, a)[0], O.qian_ciftleri("test_a"), n=58)


def yukle():
    m = HaoTam()
    for ad, alt in (("hao_rdn", m.rdn), ("hao_rrn", m.rrn), ("hao_rfn", m.rfn)):
        if O.agirlik_yukle(alt, ad) is None:
            return None
    return m.to(O.CIHAZ).eval()


@torch.no_grad()
def temizle(model, img):
    x = O.tensor(img)[None].to(O.CIHAZ)
    y, M, p = model(x)
    return O.numpy_(y[0]), {"damla maskesi": M[0, 0].cpu().numpy(), "damla olasılığı": p[0, 0].cpu().numpy()}
