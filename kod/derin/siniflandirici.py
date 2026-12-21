"""
Kir türü sınıflandırıcısı (makalelerde yok; projenin "resimde kir var mı, varsa ne?" adımı).
Çok etiketli: [damla, bugu, cizik, leke, yansima]. Hepsi 0 ise temiz.
Etiketler veri setlerinden gelir:
  Qian rain -> damla          He spray/rain -> damla + bugu      Wang in -> cizik
  SIDL water -> damla         SIDL scratch -> cizik               SIDL dust, finger -> leke
  Tüm temiz eşler (Qian gt, He landscape, Wang ref, SIDL target, SIDL clean film) -> temiz
TintedGlass-RDT I (gerçek + sentetik) ve OpenRR-5k blended -> yansima; T / transmission -> temiz.
Eğitimde ayrıca yansımasız görüntülerin %25'ine yapay yansıma (I = a*T + b*R) eklenir (bkz. Veri).
SIDL "mixed" içeriği belirsiz olduğu için eğitimde kullanılmaz.
Ağ: ImageNet ön-eğitimli ResNet-18, son katman 5 çıkış (sigmoid).
"""
from __future__ import annotations

import random
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from . import ortak as O

ETIKETLER = ["damla", "bugu", "cizik", "leke", "yansima"]
GIRDI = 224


def ornekler(bolumler):
    """bolumler: {'qian': 'train', 'he': 'train', 'wang': 'train', 'sidl': 'train'} -> [(yol, etiket, grup)]"""
    out = []
    def ekle(yol, et, grup):
        et = list(et) + [0] * (len(ETIKETLER) - len(et))
        out.append((yol, np.array(et, np.float32), grup))
    if "qian" in bolumler:
        for k, t in O.qian_ciftleri(bolumler["qian"]):
            ekle(k, [1, 0, 0, 0], "qian_kirli"); ekle(t, [0, 0, 0, 0], "qian_temiz")
    if "he" in bolumler:
        temizler = set()
        for k, t in O.he_ciftleri(bolumler["he"]):
            ekle(k, [1, 1, 0, 0], "he_kirli"); temizler.add(t)
        for t in sorted(temizler):
            ekle(t, [0, 0, 0, 0], "he_temiz")
    if "wang" in bolumler:
        for k, t in O.wang_ciftleri(bolumler["wang"]):
            ekle(k, [0, 0, 1, 0], "wang_kirli"); ekle(t, [0, 0, 0, 0], "wang_temiz")
    if "sidl" in bolumler:
        harita = {"water": [1, 0, 0, 0], "scratch": [0, 0, 1, 0], "dust": [0, 0, 0, 1],
                  "finger": [0, 0, 0, 1], "clean": [0, 0, 0, 0]}
        hedefler = set()
        tr, ayrik = O.sidl_bolumleri(list(harita))
        for k, t, tur, _ in (tr if bolumler["sidl"] == "egitim" else ayrik):
            ekle(k, harita[tur], f"sidl_{tur}"); hedefler.add(t)
        for t in sorted(hedefler):
            ekle(t, [0, 0, 0, 0], "sidl_temiz")
    if "yansima" in bolumler:
        from . import licao as L
        if bolumler["yansima"] == "train":
            gercek, sentetik = L.yansima_ciftleri(), L.yansima_sentetik()
            for k, _ in gercek:
                ekle(k, [0, 0, 0, 0, 1], "yansima_kirli")
            for t in sorted({t for _, t in gercek}):
                ekle(t, [0, 0, 0, 0, 0], "yansima_temiz")
            for k, _ in sentetik:
                ekle(k, [0, 0, 0, 0, 1], "yansima_sentetik_kirli")
            for t in sorted({t for _, t in sentetik}):
                ekle(t, [0, 0, 0, 0, 0], "yansima_sentetik_temiz")
            for k, t in L.openrr_ciftleri("train"):
                ekle(k, [0, 0, 0, 0, 1], "openrr_kirli"); ekle(t, [0, 0, 0, 0, 0], "openrr_temiz")
        else:
            for ad, ciftler in L.yansima_test().items():
                g = "openrr" if ad == "yansima_openrr" else "yansima"
                for k, t in ciftler:
                    ekle(k, [0, 0, 0, 0, 1], f"{g}_kirli"); ekle(t, [0, 0, 0, 0, 0], f"{g}_temiz")
    return out


def _hazirla(img, egitim):
    h, w = img.shape[:2]
    s = 256 / min(h, w)
    img = cv2.resize(img, (max(GIRDI, round(w * s)), max(GIRDI, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    if egitim:
        y, x = random.randint(0, h - GIRDI), random.randint(0, w - GIRDI)
        img = img[y:y + GIRDI, x:x + GIRDI]
        if random.random() < 0.5:
            img = img[:, ::-1]
    else:
        y, x = (h - GIRDI) // 2, (w - GIRDI) // 2
        img = img[y:y + GIRDI, x:x + GIRDI]
    m = np.array([0.485, 0.456, 0.406], np.float32)
    s_ = np.array([0.229, 0.224, 0.225], np.float32)
    return O.tensor((img - m) / s_)


def yapay_yansima(img, diger):
    """TintedGlass-RDT'nin görüntü modeline göre yapay yansıma: I = a*T + b*R.
    R başka bir görüntüden alınır, hafif bulanıklaştırılır ve renk doygunluğu azaltılır."""
    h, w = img.shape[:2]
    r = cv2.resize(diger, (w, h), interpolation=cv2.INTER_AREA)
    if random.random() < 0.5:
        r = r[:, ::-1]
    r = cv2.GaussianBlur(np.ascontiguousarray(r), (0, 0), random.uniform(0.5, 3.0))
    gri = r.mean(2, keepdims=True)
    r = gri + random.uniform(0.2, 0.8) * (r - gri)
    a, b = random.uniform(0.6, 0.95), random.uniform(0.15, 0.45)
    return np.clip(a * img + b * r, 0, 1).astype(np.float32)


class Veri(Dataset):
    """Eğitimde yansımasız görüntülerin bir kısmına (YANSIMA_OLASILIK) yapay yansıma eklenir ve yansıma
    etiketi 1 yapılır. TintedGlass'taki yansımasız sahnelere de uygulandığı için model sahnenin yerini
    değil yansımanın kendisini öğrenir."""
    parca = 1
    YANSIMA_OLASILIK = 0.25

    def __init__(self, liste, egitim=True):
        self.l, self.egitim = liste, egitim

    def __len__(self):
        return len(self.l)

    def __getitem__(self, i):
        yol, et, _ = self.l[i]
        img = O.oku(yol, 768)
        if self.egitim and et[-1] == 0 and random.random() < self.YANSIMA_OLASILIK:
            diger = O.oku(self.l[random.randrange(len(self.l))][0], 768)
            img, et = yapay_yansima(img, diger), et.copy()
            et[-1] = 1
        return {"x": _hazirla(img, self.egitim)[None], "y": torch.from_numpy(et)[None]}


def ag(imagenet=True):
    """imagenet=False: yalnızca yapı (eğitilmiş ağırlık yüklenecekse ImageNet ağırlığını internetten indirmeye gerek yok)."""
    from torchvision.models import resnet18, ResNet18_Weights
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if imagenet else None)
    m.fc = nn.Linear(m.fc.in_features, len(ETIKETLER))
    return m


def egit(sure=20, workers=4):
    liste = ornekler({"qian": "train", "he": "train", "wang": "train", "sidl": "egitim", "yansima": "train"})
    say = Counter(g for _, _, g in liste)
    print("[siniflandirici] gruplar:", dict(say), flush=True)
    agirlik = [1.0 / say[g] for _, _, g in liste]
    veri = Veri(liste)
    ornekleyici = WeightedRandomSampler(agirlik, num_samples=len(liste), replacement=True)

    def adim(m, b):
        return F.binary_cross_entropy_with_logits(m(b["x"]).float(), b["y"])

    O.egit("siniflandirici", ag(), veri, adim, sure, 3e-4, 64, lr_min=1e-6, workers=workers,
           ornekleyici=ornekleyici)
    degerlendir()


@torch.no_grad()
def degerlendir():
    from sklearn.metrics import roc_auc_score
    m = yukle()
    test = ornekler({"qian": "test_a", "he": "val", "wang": "test", "sidl": "ayrik", "yansima": "test"})
    rng = random.Random(0)
    gruplar = {}
    for o in test:
        gruplar.setdefault(o[2], []).append(o)
    secim = [o for g in gruplar.values() for o in rng.sample(g, min(150, len(g)))]
    P, Y = [], []
    for yol, et, _ in secim:
        P.append(tahmin(m, O.oku(yol, 768))); Y.append(et)
    P, Y = np.array(P), np.array(Y)
    sonuc = {e: round(float(roc_auc_score(Y[:, i], P[:, i])), 3) for i, e in enumerate(ETIKETLER)}
    kirli_gercek, kirli_tahmin = Y.max(1) > 0, P.max(1) > 0.5
    sonuc["temiz_kirli_dogruluk"] = round(float((kirli_gercek == kirli_tahmin).mean()), 3)
    sonuc["n"] = len(secim)
    O.rapor_yaz("siniflandirici_auc", sonuc)
    print("[siniflandirici] değerlendirme (AUC):", sonuc, flush=True)


def yukle():
    return O.agirlik_yukle(ag(imagenet=False), "siniflandirici")


@torch.no_grad()
def tahmin(model, img):
    """Birkaç kırpmanın ortalaması: merkez + 4 köşe bölgesi (büyük görüntüde yerel kirleri kaçırmamak için)."""
    h, w = img.shape[:2]
    parcalar = [img]
    if min(h, w) > 400:
        for y0, x0 in ((0, 0), (0, w // 2), (h // 2, 0), (h // 2, w // 2)):
            parcalar.append(img[y0:y0 + h // 2, x0:x0 + w // 2])
    x = torch.stack([_hazirla(p, False) for p in parcalar]).to(O.CIHAZ)
    p = torch.sigmoid(model(x)).cpu().numpy()
    return np.maximum(p[0], p[1:].mean(0)) if len(p) > 1 else p[0]
