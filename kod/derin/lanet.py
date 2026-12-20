"""
Dong ve ark. 2021, "Location-aware Single Image Reflection Removal" (ICCV 2021), LANet.

Makaledeki yapı (yazarların açık kodu: github.com/zdlarr/Location-aware-SIRR, yalnızca çıkarım kodu):
  - Yinelemeli ağ, N = 3 adım. Her adımın girdisi [I, T_{i-1}] (T_0 = I).
  - 1. aşama: Yansıma tespit modülü (RDM). [I, T] çiftinin 1, 1/2, 1/4, 1/8 ölçekli Laplace
    özelliklerinden (öğrenilebilir 3×3 Laplace çekirdeği [0,-1,0; -1,4,-1; 0,-1,0]) olasılıksal
    yansıma güven haritası C (RCMap) üretilir. Laplace özellikleri (1 - C) ile çarpılarak geçirgen
    katmana ait özellikler bastırılır; bir ConvLSTM bloğu yansıma katmanı R_i'yi tahmin eder.
  - 2. aşama: [I, T_{i-1}, R_i, C_i] girdisiyle CBAM dikkatli kodlayıcı-kod çözücü T_i'yi üretir.
  - Kayıp (Denklem 15): L = 0.4 L_comp + 0.2 L_p + 0.4 L_mix + 0.01 L_adv
      L_comp: sentetik çiftlerde (1 - C_i)∘T + R ≈ I ve α·g⁻¹(T) + g⁻¹(R_i) ≈ g⁻¹(I)
      L_p   : VGG algısal kayıp, 1/4, 1/2 ve tam ölçekli çıktılar (γ = 0.6, 0.8, 1)
      L_mix : 0.84 (1 - SSIM) + 0.16 L1, her adım θ^{N-i} ağırlıklı (θ = 0.85)
  - Laplace çekirdeğinin gradyanı 0.25 ile kırpılır; Adam (β = 0.5, 0.99), toplu boyut 2.

Bu projedeki uyarlamalar (6 GB ekran kartı ve kısıtlı süre nedeniyle):
  - Yazarların yayımladığı ağırlıklardan başlanır (ince ayar); makaledeki 60 dönemlik sıfırdan eğitim yapılmaz.
  - Algısal kayıpta VGG-19 yerine bilgisayarda zaten bulunan VGG-16 kullanılır (relu1_2 ... relu5_3).
  - Çekişmeli kayıp (ağırlığı 0.01) kullanılmaz.
  - Sentetik çiftler Pascal VOC 2012 görüntülerinden eğitim sırasında üretilir (Zhang ve ark. 2018
    ile aynı gama uzayında karıştırma, α ∈ [0.8, 1]); gerçek çiftler Berkeley (Zhang 2018),
    Nature (IBCLN 2020), TintedGlass-RDT ve OpenRR-5k'dan alınır.
"""
from __future__ import annotations

import glob
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from . import ortak as O
from . import licao as L

N_ADIM = 3
TETA = 0.85
HAZIR = os.path.join(O.KOK, "agirliklar", "lanet_dong2021_hazir.pth")   # yazarların yayımladığı ağırlıklar


# ------------------------------------------------------------------ model (yazarların kodundan; parametre adları aynı)
class Conv2DLayer(nn.Sequential):
    def __init__(self, cin, cout, k, stride, padding=None, dilation=1, norm=None, act=None, bias=False):
        super().__init__()
        padding = dilation * (k - 1) // 2 if padding is None else padding
        self.add_module("conv2d", nn.Conv2d(cin, cout, k, stride, padding, dilation=dilation, bias=bias))
        if norm is not None:
            self.add_module("norm", norm(cout))
        if act is not None:
            self.add_module("act", act)


class SElayer(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.se = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(True), nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        b, c = x.shape[:2]
        return x * self.se(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)


class ResidualBlock(nn.Module):
    """SE-ResBlock."""

    def __init__(self, c, norm=None, se_reduction=None, res_scale=1, act=None):
        super().__init__()
        act = nn.ReLU(True) if act is None else act
        self.conv1 = Conv2DLayer(c, c, 3, 1, norm=norm, act=act)
        self.conv2 = Conv2DLayer(c, c, 3, 1, norm=norm)
        self.se_layer = SElayer(c, se_reduction) if se_reduction else None
        self.res_scale = res_scale

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        if self.se_layer:
            y = self.se_layer(y)
        return x + y * self.res_scale


class ChannelAttention(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.avg_pool, self.max_pool = nn.AdaptiveAvgPool2d(1), nn.AdaptiveMaxPool2d(1)
        self.fc_1 = nn.Conv2d(c, c // r, 1, bias=False)
        self.relu = nn.ReLU(True)
        self.fc_2 = nn.Conv2d(c // r, c, 1, bias=False)

    def forward(self, x):
        f = lambda z: self.fc_2(self.relu(self.fc_1(z)))
        return torch.sigmoid(f(self.avg_pool(x)) + f(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        return torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class CBAMlayer(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.channel_layer, self.spatial_layer = ChannelAttention(c, r), SpatialAttention()

    def forward(self, x):
        x = self.channel_layer(x) * x
        return self.spatial_layer(x) * x


class ResidualCbamBlock(nn.Module):
    def __init__(self, c, cbam_reduction):
        super().__init__()
        self.conv1 = Conv2DLayer(c, c, 3, 1, act=nn.ReLU(True))
        self.conv2 = Conv2DLayer(c, c, 3, 1)
        self.cbam_layer = CBAMlayer(c, cbam_reduction)

    def forward(self, x):
        return x + self.cbam_layer(self.conv2(self.conv1(x)))


class LaplacianPyramid(nn.Module):
    """Öğrenilebilir Laplace çekirdeğiyle 1, 1/2, 1/4, 1/8 ölçekte ikinci türev (Denklem 4)."""

    def __init__(self, dim=6):
        super().__init__()
        self.dim = dim
        k = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float32)
        self.kernel = nn.Parameter(torch.from_numpy(np.repeat(k[None, None], dim, 0)))

    def forward(self, x):
        H, W = x.shape[-2:]
        out = []
        for s in (0.125, 0.25, 0.5):
            xs = F.interpolate(x, scale_factor=s, mode="bilinear")
            lap = F.conv2d(xs, self.kernel.to(xs.dtype), groups=self.dim, padding=1)
            out.append(F.interpolate(lap, size=(H, W), mode="bilinear"))
        out.append(F.conv2d(x, self.kernel.to(x.dtype), groups=self.dim, padding=1))
        return torch.cat(out, 1)


def _cr(cin, cout, k=3, s=1, p=1, d=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, dilation=d), nn.ReLU())


def _yukari(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.ReflectionPad2d((1, 0, 1, 0)),
                         nn.AvgPool2d(2, stride=1), nn.ReLU())


class LRM(nn.Module):
    """Bir yineleme adımı: (I, T_{i-1}, h, c) -> (h, c, C_i, R_i, T_i^{1/4}, T_i^{1/2}, T_i)."""

    def __init__(self):
        super().__init__()
        self.lap_pyramid = LaplacianPyramid(6)
        self.det_conv0 = nn.Sequential(nn.Conv2d(6, 32, 3, 1, 1), nn.ReLU())
        for ad in ["det_conv1", "det_conv2", "det_conv3", "det_conv4", "det_conv4_1", "det_conv4_2"]:
            setattr(self, ad, ResidualBlock(32, se_reduction=2, res_scale=0.1))
        self.det_conv5 = nn.Sequential(nn.Conv2d(24, 32, 3, 1, 1), nn.PReLU())
        for i in range(6, 12):
            setattr(self, f"det_conv{i}", ResidualBlock(32, se_reduction=2, res_scale=0.1, act=nn.PReLU()))
        self.p_relu = nn.PReLU()
        self.relu = nn.ReLU()
        self.det_conv_mask0 = nn.Sequential(nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 1, 3, 1, 1), nn.Sigmoid())
        self.conv_i = nn.Sequential(nn.Conv2d(128, 64, 3, 1, 1), nn.Sigmoid())
        self.conv_f = nn.Sequential(nn.Conv2d(128, 64, 3, 1, 1), nn.Sigmoid())
        self.conv_g = nn.Sequential(nn.Conv2d(128, 64, 3, 1, 1), nn.Tanh())
        self.conv_o = nn.Sequential(nn.Conv2d(128, 64, 3, 1, 1), nn.Sigmoid())
        self.det_conv_mask1 = nn.Sequential(nn.Conv2d(64, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 3, 3, 1, 1), nn.ReLU())
        # 2. aşama: kodlayıcı-kod çözücü
        self.conv1 = _cr(10, 64, 5, 1, 2)
        self.conv2, self.conv3 = _cr(64, 128, 3, 2, 1), _cr(128, 128)
        self.conv4, self.conv5, self.conv6 = _cr(128, 256, 3, 2, 1), _cr(256, 256), _cr(256, 256)
        self.diconv1, self.diconv2 = _cr(256, 256, 3, 1, 2, 2), _cr(256, 256, 3, 1, 4, 4)
        self.diconv3, self.diconv4 = _cr(256, 256, 3, 1, 8, 8), _cr(256, 256, 3, 1, 16, 16)
        self.conv7, self.conv8 = _cr(256, 256), _cr(256, 256)
        self.deconv1, self.conv9 = _yukari(256, 128), _cr(128, 128)
        self.deconv2, self.conv10 = _yukari(128, 64), _cr(64, 32)
        self.outframe1, self.outframe2, self.output = _cr(256, 3), _cr(128, 3), _cr(32, 3)
        self.cbam_block0 = ResidualCbamBlock(64, 2)
        self.cbam_block1, self.cbam_block2 = ResidualCbamBlock(128, 4), ResidualCbamBlock(128, 4)
        self.cbam_block3, self.cbam_block4, self.cbam_block5 = (ResidualCbamBlock(256, 8) for _ in range(3))

    def forward(self, I, T, h, c):
        x = torch.cat([I, T], 1)
        lap = self.lap_pyramid(x)
        # 1. aşama: RDM ve yansıma tahmini
        x = self.det_conv0(x)
        for ad in ["det_conv1", "det_conv2", "det_conv3", "det_conv4", "det_conv4_1", "det_conv4_2"]:
            x = F.relu(getattr(self, ad)(x))
        lap = self.det_conv5(lap)
        for i in (6, 7, 8):
            lap = self.p_relu(getattr(self, f"det_conv{i}")(lap))
        c_map = self.det_conv_mask0(lap)                  # yansıma güven haritası C_i (Denklem 5)
        for i in (9, 10, 11):
            lap = self.p_relu(getattr(self, f"det_conv{i}")(lap))
        lap = (1 - c_map) * lap                           # geçirgen katman özelliklerinin bastırılması
        x = torch.cat([x, lap, h], 1)
        i_, f_, g_, o_ = self.conv_i(x), self.conv_f(x), self.conv_g(x), self.conv_o(x)
        c = f_ * c + i_ * g_
        h = o_ * torch.tanh(c)
        reflect = self.det_conv_mask1(h)
        # 2. aşama: T_i
        x = self.cbam_block0(self.conv1(torch.cat([I, T, reflect, c_map], 1)))
        res1 = x
        x = self.cbam_block2(self.cbam_block1(self.conv3(self.conv2(x))))
        res2 = x
        x = self.cbam_block5(self.cbam_block4(self.cbam_block3(self.conv6(self.conv5(self.conv4(x))))))
        x = self.conv8(self.conv7(self.diconv4(self.diconv3(self.diconv2(self.diconv1(x))))))
        frame1 = self.outframe1(x)
        x = self.conv9(self.deconv1(x) + res2)
        frame2 = self.outframe2(x)
        x = self.output(self.conv10(self.deconv2(x) + res1))
        return h, c, c_map, reflect, frame1, frame2, x


class LANet(nn.Module):
    def __init__(self):
        super().__init__()
        self.netG_T = LRM()
        # Laplace çekirdeğinin öğrenilmiş hali başlangıç değerine yakın kalsın diye gradyanı kırpılır.
        self.netG_T.lap_pyramid.kernel.register_hook(lambda g: g.clamp(-0.25, 0.25))

    def forward(self, I):
        """I: [0, 1]. Çıkış: adım başına (T_i, R_i, C_i) ve son adımın 1/4, 1/2 ölçekli T'si."""
        H, W = I.shape[-2:]
        xp = F.pad(I, (0, (8 - W % 8) % 8, 0, (8 - H % 8) % 8), mode="reflect")
        b, _, h_, w_ = xp.shape
        h = xp.new_zeros(b, 64, h_, w_)
        c = xp.new_zeros(b, 64, h_, w_)
        T = xp
        adimlar = []
        for _ in range(N_ADIM):
            h, c, cm, R, f1, f2, T = self.netG_T(xp, T, h, c)
            adimlar.append((T[..., :H, :W], R[..., :H, :W], cm[..., :H, :W]))
        return adimlar, f1, f2


def yeni_model(hazir=True):
    m = LANet()
    if hazir:
        if not os.path.exists(HAZIR):
            raise FileNotFoundError(f"LANet hazır ağırlıkları bulunamadı: {HAZIR}")
        m.netG_T.load_state_dict(torch.load(HAZIR, map_location="cpu", weights_only=True))
    return m


# ------------------------------------------------------------------ kayıp
_VGG = None
_ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_VGG_KATMAN = (3, 8, 15, 22, 29)          # VGG-16 relu1_2, relu2_2, relu3_3, relu4_3, relu5_3


def _vgg(x):
    global _VGG
    if _VGG is None:
        from torchvision.models import vgg16, VGG16_Weights
        _VGG = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:30].to(x.device).eval()
        for p in _VGG.parameters():
            p.requires_grad_(False)
    x = (x - _ORT.to(x.device)) / _STD.to(x.device)
    out = []
    for i, k in enumerate(_VGG):
        x = k(x)
        if i in _VGG_KATMAN:
            out.append(x)
    return out


def kayip_algisal(y, t):
    return sum(F.l1_loss(a, b) for a, b in zip(_vgg(y), _vgg(t)))


def _ssim(y, t):
    from pytorch_msssim import ssim
    return ssim(y, t, data_range=1.0, size_average=False)          # örnek başına


def _ginv(x):
    return x.clamp(0, 1) ** 2.2


def _adim(m, b):
    I, T = b["kirli"], b["temiz"]
    sent = b["sentetik"].view(-1)                                     # 1: R ve α biliniyor
    adimlar, f1, f2 = m(I)
    lmix = lcomp = 0
    for i, (Ti, Ri, Ci) in enumerate(adimlar, 1):
        w = TETA ** (N_ADIM - i)
        Ti, Ri, Ci = Ti.float(), Ri.float(), Ci.float()
        with torch.autocast("cuda", enabled=False):
            lmix = lmix + w * (0.84 * (1 - _ssim(Ti.clamp(0, 1), T)).mean() + 0.16 * (Ti - T).abs().mean())
            if sent.sum() > 0:
                R, a = b["yansima"], b["alfa"].view(-1, 1, 1, 1)
                k = sent.view(-1, 1, 1, 1)
                n = sent.sum() * I[0].numel()
                lc = (((1 - Ci) * T + R - I) ** 2 * k).sum() / n                       # Denklem 7-8
                gI = _ginv(I)
                lr1 = (((a * _ginv(T) + _ginv(Ri) - gI) ** 2) * k).sum() / n
                lr2 = (((a * _ginv(Ti) + _ginv(Ri) - gI) ** 2) * k).sum() / n
                lcomp = lcomp + w * (lc + lr1 + lr2)
    TN = adimlar[-1][0]
    H, W = TN.shape[-2:]
    t2 = F.interpolate(T, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    t4 = F.interpolate(T, size=f1.shape[-2:], mode="bilinear", align_corners=False)
    lp = kayip_algisal(TN, T) + 0.8 * kayip_algisal(f2, t2) + 0.6 * kayip_algisal(f1, t4)
    return 0.4 * lcomp + 0.2 * lp + 0.4 * lmix


# ------------------------------------------------------------------ veri
VOC = os.path.join(O.VERI, "MENet", "pascal_voc2012", "VOCdevkit", "VOC2012", "JPEGImages")
BERKELEY = os.path.join(O.VERI, "MENet", "berkeley", "real")
NATURE = os.path.join(O.VERI, "IBCLN_Nature_2020")
SIR2 = os.path.join(O.VERI, "Wan2017_SIR2", "SIR2")
BERKELEY_TEST = {3, 4, 9, 12, 15, 22, 23, 25, 29, 39, 46, 47, 58, 86, 87, 89, 93, 103, 107, 110}


def berkeley_ciftleri(test=False):
    """Zhang ve ark. 2018 gerçek çiftleri; yazarların belirttiği 20 test numarası ayrılır."""
    out = []
    for f in sorted(os.listdir(os.path.join(BERKELEY, "blended"))):
        t = os.path.join(BERKELEY, "transmission_layer", f)
        if os.path.exists(t) and (int(f.split(".")[0]) in BERKELEY_TEST) == test:
            out.append((os.path.join(BERKELEY, "blended", f), t))
    return out


def nature_ciftleri(test=False):
    """IBCLN Nature: eğitim 200 (natural_I / natural_T), test 20 (testB = I, testA1 = T)."""
    a, b = ("testB", "testA1") if test else ("natural_I", "natural_T")
    return [(os.path.join(NATURE, a, f), os.path.join(NATURE, b, f))
            for f in sorted(os.listdir(os.path.join(NATURE, a))) if os.path.exists(os.path.join(NATURE, b, f))]


def sir2_ciftleri():
    """SIR² (Wan ve ark. 2017): Postcard 199, SolidObject 200, Wild 101 üçlü (m: karışım, g: geçirgen)."""
    out = {}
    for ad in ("Postcard", "SolidObject", "Wild"):
        c = []
        for m in glob.glob(os.path.join(SIR2, ad, "**", "*"), recursive=True):
            b = os.path.basename(m)
            if b.startswith("m.") or "-m-" in b:
                g = os.path.join(os.path.dirname(m), b.replace("-m-", "-g-") if "-m-" in b else "g" + b[1:])
                if os.path.exists(g):
                    c.append((m, g))
        out[ad] = sorted(c)
    return out


def _rastgele_kirp(img, k):
    H, W = img.shape[:2]
    s = k / min(H, W) * random.uniform(1.0, 1.6)
    img = cv2.resize(img, (max(k, round(W * s)), max(k, round(H * s))), interpolation=cv2.INTER_AREA)
    H, W = img.shape[:2]
    y, x = random.randint(0, H - k), random.randint(0, W - k)
    return img[y:y + k, x:x + k]


def sentetik_uret(T, R):
    """Zhang ve ark. 2018 / LANet Denklem 6: gama uzayında Ĩ = α·T̃ + R̃, α ∈ [0.8, 1].
    R bulanıklaştırılır (odak dışı yansıma); taşan parlaklık R'den düşülür. Çıkış: I, T, R, α."""
    a = random.uniform(0.8, 1.0)
    sigma = random.uniform(1, 5)
    Rb = cv2.GaussianBlur(R, (0, 0), sigma)
    Tt, Rt = T ** 2.2, Rb ** 2.2 * random.uniform(0.6, 1.0)
    I = a * Tt + Rt
    for c in range(3):
        tas = I[..., c] > 1
        if tas.any():
            Rt[..., c] = np.clip(Rt[..., c] - 1.3 * float((I[..., c][tas] - 1).mean()), 0, 1)
    I = np.clip(a * Tt + Rt, 0, 1)
    return I ** (1 / 2.2), T, Rt ** (1 / 2.2), a


class YansimaVeri(Dataset):
    """Her örnek ya Pascal VOC'tan anında üretilen sentetik üçlü (I, T, R; p = SENTETIK) ya da gerçek bir
    çifttir. Gerçek çiftler gruplardan ağırlıklı seçilir: küçük ama nitelikli setler (Berkeley, Nature)
    büyük OpenRR-5k içinde kaybolmasın diye."""
    SENTETIK = 0.4
    parca = 1

    def __init__(self, gruplar, voc, kirp=256, uzunluk=8000):
        self.g = [(ad, c, w) for ad, c, w in gruplar if c]
        self.w = np.array([w for _, _, w in self.g], np.float64); self.w /= self.w.sum()
        self.voc, self.k, self.n = voc, kirp, uzunluk

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        k = self.k
        if self.voc and random.random() < self.SENTETIK:
            T = _rastgele_kirp(O.oku(random.choice(self.voc)), k)
            R = _rastgele_kirp(O.oku(random.choice(self.voc)), k)
            I, T, R, a = sentetik_uret(T, R)
            sent = 1.0
        else:
            _, ciftler, _ = self.g[np.random.choice(len(self.g), p=self.w)]
            yi, yt = random.choice(ciftler)
            I, T = O.oku(yi, 900), O.oku(yt)
            if T.shape != I.shape:
                T = cv2.resize(T, (I.shape[1], I.shape[0]), interpolation=cv2.INTER_AREA)
            H, W = I.shape[:2]
            s = k / min(H, W) * random.uniform(1.0, 2.0)          # bağlam için kırpmadan önce küçült
            boyut = (max(k, round(W * s)), max(k, round(H * s)))
            I, T = (cv2.resize(x, boyut, interpolation=cv2.INTER_AREA) for x in (I, T))
            y, x = random.randint(0, boyut[1] - k), random.randint(0, boyut[0] - k)
            I, T = I[y:y + k, x:x + k], T[y:y + k, x:x + k]
            R, a, sent = np.zeros_like(I), 1.0, 0.0
        if random.random() < 0.5:
            I, T, R = I[:, ::-1], T[:, ::-1], R[:, ::-1]
        t = lambda z: O.tensor(np.ascontiguousarray(z, np.float32))[None]
        return {"kirli": t(I), "temiz": t(T), "yansima": t(R),
                "alfa": torch.tensor([[a]], dtype=torch.float32), "sentetik": torch.tensor([[sent]], dtype=torch.float32)}


def _veri():
    voc = sorted(glob.glob(os.path.join(VOC, "*.jpg")))
    gruplar = [("berkeley", berkeley_ciftleri(), 0.2), ("nature", nature_ciftleri(), 0.2),
               ("tinted_gercek", L.yansima_ciftleri(), 0.15), ("tinted_sentetik", L.yansima_sentetik(), 0.15),
               ("openrr", L.openrr_ciftleri("train"), 0.3)]
    for ad, c, _ in gruplar:
        print(f"[lanet] {ad}: {len(c)} çift", flush=True)
    print(f"[lanet] Pascal VOC: {len(voc)} görüntü (sentetik üretim)", flush=True)
    return YansimaVeri(gruplar, voc)


def test_setleri():
    t = dict(L.yansima_test())
    t["berkeley_real20"] = berkeley_ciftleri(test=True)
    t["nature20"] = nature_ciftleri(test=True)
    for ad, c in sir2_ciftleri().items():
        t[f"sir2_{ad.lower()}"] = c
    return t


def egit(sure=90, workers=4):
    O.egit("lanet", yeni_model(hazir=True), _veri(), _adim, sure, 1e-4, 2, lr_min=1e-6, betas=(0.5, 0.99),
           workers=workers)
    degerlendir()


def yukle():
    return O.agirlik_yukle(LANet(), "lanet")


# ------------------------------------------------------------------ çıkarım
@torch.no_grad()
def _ileri(model, img):
    x = O.tensor(img)[None].to(O.CIHAZ)
    with torch.autocast("cuda", dtype=torch.float16, enabled=O.CIHAZ == "cuda"):
        adimlar, _, _ = model(x)
    T, R, C = adimlar[-1]
    return O.numpy_(T[0].float()), O.numpy_(R[0].float()), C[0, 0].float().cpu().numpy()


ISLEM_KENAR = None  # 512 denendi: daha keskin ama gerçek görüntülerde yansımayı kaldırmadığı için kapatıldı;
                    # uygulama görüntüyü kendi boyutunda (en fazla 1280 piksel) işler


def _ayrinti_aktar(kucuk, temiz, s=1.0):
    """Ağın yumuşattığı en ince bandı (σ=s) girdinin aynı bandıyla değiştirir."""
    G = lambda x: cv2.GaussianBlur(x, (0, 0), s)
    return temiz + (kucuk - G(kucuk)) - (temiz - G(temiz))


def temizle(model, img, islem_kenar=ISLEM_KENAR):
    """Uzun kenarı islem_kenar'dan büyük görüntüde yansıma küçük ölçekte kaldırılır, sonuç büyütülür ve
    küçültmede kaybolan ince ayrıntılar orijinal görüntüden geri eklenir (yansımalar çoğunlukla odak dışı,
    yani alçak frekanslı olduğundan bu bant büyük ölçüde arka plana aittir). Test setlerinde 1280 pikselde
    doğrudan işlemeye göre ortalama PSNR 21,2 → 23,6 dB, keskinlik girdi düzeyinde.
    Çıkış: (temiz görüntü, {"yansıma güven haritası": C, "yansıma katmanı": R})."""
    H, W = img.shape[:2]
    if islem_kenar and max(H, W) > islem_kenar:
        k = islem_kenar / max(H, W)
        kucuk = cv2.resize(img, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA)
        T, R, C = _ileri(model, kucuk)
        T = _ayrinti_aktar(kucuk, T)
        buyut = lambda x: cv2.resize(x, (W, H), interpolation=cv2.INTER_CUBIC)
        T = np.clip(buyut(T) + (img - buyut(kucuk)), 0, 1)
        R, C = buyut(R), buyut(C)
    else:
        T, R, C = _ileri(model, img)
    R = np.clip(R / max(float(np.percentile(R, 99.5)), 1e-3), 0, 1)   # görüntülemek için parlaklığı ölçekle
    return T.astype(np.float32), {"yansıma güven haritası": C, "yansıma katmanı": R}


def degerlendir(model=None, onek="lanet", max_kenar=720):
    model = (model or yukle()).to(O.CIHAZ).eval()
    for ad, ciftler in test_setleri().items():
        if ciftler:
            O.degerlendir(f"{onek}_{ad}", lambda a: temizle(model, a, islem_kenar=None)[0], ciftler, n=len(ciftler), max_kenar=max_kenar)
