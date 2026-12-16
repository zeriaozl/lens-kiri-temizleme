"""
He, Shang, Luo 2022 - "Adherent Mist and Raindrop Removal from a Single Image Using Attentive
Convolutional Network". FFA-Net gövdesi (temel blok: kanal + piksel dikkati) + her gruba bir
IPA (interpolasyon tabanlı piramit dikkat) bloğu. Kayıp: MAE + 0.04 * algısal (VGG16 3. blok).
Makalede 6 grup x 19 blok (114 blok). 6 GB GPU ve sınırlı süre için varsayılan 3 grup x 10 blok;
bu küçültme makaleden farklıdır.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ortak as O

N_GRUP, N_BLOK, KANAL = 3, 10, 64


class CA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c // 8, 1), nn.ReLU(True),
                               nn.Conv2d(c // 8, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.f(x)


class PA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c // 8, 1), nn.ReLU(True), nn.Conv2d(c // 8, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.f(x)


class Blok(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.c2, self.ca, self.pa = nn.Conv2d(c, c, 3, 1, 1), nn.Conv2d(c, c, 3, 1, 1), CA(c), PA(c)

    def forward(self, x):
        r = F.relu(self.c1(x)) + x
        return self.pa(self.ca(self.c2(r))) + x


class IPA(nn.Module):
    """Özellik haritası N kez büyütülüp N kez küçültülür (bilineer), her ölçekte 2 konv dikkat
    haritası üretir, haritalar orijinal boyutta toplanıp özellikle çarpılır.
    Büyütme oranı makalede sayı olarak verilmemiş: 2 varsayıldı."""
    def __init__(self, c, N=1, oran=2.0):
        super().__init__()
        self.N, self.oran = N, oran
        self.dikkat = nn.ModuleList([nn.Sequential(nn.Conv2d(c, c // 8, 3, 1, 1), nn.ReLU(True),
                                                   nn.Conv2d(c // 8, 1, 3, 1, 1)) for _ in range(2 * N + 1)])

    def forward(self, x):
        h, w = x.shape[-2:]
        toplam, j = self.dikkat[0](x), 1
        for i in range(1, self.N + 1):
            for f in (self.oran ** i, self.oran ** -i):
                xi = F.interpolate(x, scale_factor=f, mode="bilinear", align_corners=False)
                toplam = toplam + F.interpolate(self.dikkat[j](xi), size=(h, w), mode="bilinear",
                                                align_corners=False)
                j += 1
        return x * torch.sigmoid(toplam)


class Grup(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.f = nn.Sequential(*[Blok(c) for _ in range(n)], IPA(c), nn.Conv2d(c, c, 3, 1, 1))

    def forward(self, x):
        return x + self.f(x)


class HeAg(nn.Module):
    def __init__(self, c=KANAL, n_grup=N_GRUP, n_blok=N_BLOK):
        super().__init__()
        self.n = n_grup
        self.bas = nn.Conv2d(3, c, 3, 1, 1)
        self.gruplar = nn.ModuleList([Grup(c, n_blok) for _ in range(n_grup)])
        self.agirlik = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c * n_grup, c // 8, 1), nn.ReLU(True),
                                     nn.Conv2d(c // 8, c * n_grup, 1), nn.Sigmoid())
        self.pa = PA(c)
        self.son = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.Conv2d(c, 3, 3, 1, 1))

    def forward(self, x):
        h, cikislar = self.bas(x), []
        for g in self.gruplar:
            h = g(h)
            cikislar.append(h)
        w = self.agirlik(torch.cat(cikislar, 1)).view(x.shape[0], self.n, -1, 1, 1)
        kaynas = (w * torch.stack(cikislar, 1)).sum(1)            # FFA özellik kaynaştırma
        return x + self.son(self.pa(kaynas))                       # global residual


class Algisal(nn.Module):
    """VGG16 (ImageNet) 3. blok çıkışında MSE."""
    def __init__(self):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        self.f = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in self.f.parameters():
            p.requires_grad = False
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):
        n = lambda t: (t - self.m) / self.s
        return F.mse_loss(self.f(n(x)).float(), self.f(n(y)).float())


def egit(sure=120, workers=4):
    algisal = Algisal().to(O.CIHAZ)

    def adim(m, b):
        y = m(b["kirli"])
        return F.l1_loss(y.float(), b["temiz"]) + 0.04 * algisal(y, b["temiz"])

    veri = O.CiftVeri(O.he_ciftleri("train"), kirp=240, parca=1)          # makaledeki gibi 240 px, batch 2
    O.egit("he", HeAg(), veri, adim, sure, 1e-4, 2, lr_min=1e-6, workers=workers)
    model = yukle()
    O.degerlendir("he", lambda a: temizle(model, a)[0], O.he_ciftleri("test"), n=60)


def yukle():
    return O.agirlik_yukle(HeAg(), "he")


@torch.no_grad()
def temizle(model, img):
    x = O.tensor(img)[None].to(O.CIHAZ)
    with torch.autocast("cuda", dtype=torch.float16, enabled=O.CIHAZ == "cuda"):
        y = model(x)
    return O.numpy_(y[0]), {}
