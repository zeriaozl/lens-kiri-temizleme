"""
Derin öğrenme modelleri için ortak araçlar: veri setlerinin eşleştirilmesi, veri yükleyici,
zaman bütçeli eğitim döngüsü (kaldığı yerden devam eder), değerlendirme.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

KOK = os.path.dirname(os.path.abspath(__file__))
VERI = os.path.normpath(os.path.join(KOK, "..", "..", "veri_setleri"))
AGIRLIK = os.environ.get("AGIRLIK_KLASORU") or os.path.join(KOK, "agirliklar")
RAPOR = os.path.join(AGIRLIK, "rapor.json")
CIHAZ = "cuda" if torch.cuda.is_available() and os.environ.get("CIHAZ") != "cpu" else "cpu"


# ------------------------------------------------------------------ okuma
def oku(yol, max_kenar=None):
    """cv2.imread Türkçe karakterli yolları açamıyor: baytları okuyup çöz. Çıkış float32 RGB 0-1."""
    img = cv2.imdecode(np.fromfile(yol, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Görüntü okunamadı: {yol}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if max_kenar and max(img.shape[:2]) > max_kenar:
        s = max_kenar / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255


def tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def numpy_(t):
    return t.detach().float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-12 else 10 * math.log10(1 / mse)


def kaba_maske(kirli, temiz, esik=30 / 255):
    """Qian ve Hao'nun gerçek veride kullandığı kaba damla maskesi: |kirli - temiz| > 30."""
    m = (np.abs(kirli - temiz).max(-1) > esik).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


# ------------------------------------------------------------------ veri setleri
def qian_ciftleri(bolum="train"):
    k = os.path.join(VERI, "Qian2018_YagmurDamlasi", bolum)
    out = []
    for p in sorted(glob.glob(os.path.join(k, "data", "*"))):
        ad = os.path.splitext(os.path.basename(p))[0].replace("_rain", "_clean")
        for e in (".png", ".jpg"):
            t = os.path.join(k, "gt", ad + e)
            if os.path.exists(t):
                out.append((p, t))
                break
    return out


def he_ciftleri(bolum="train"):
    """XXX.Y-spray/rain/spay.png (bozuk) <-> aynı XXX ile başlayan -landscape.png (temiz)."""
    k = os.path.join(VERI, "He2022_SisVeYagmurDamlasi", bolum)
    temiz = {}
    for p in sorted(glob.glob(os.path.join(k, "*-landscape.png"))):
        temiz.setdefault(os.path.basename(p).split(".")[0], p)
    return [(p, temiz[os.path.basename(p).split(".")[0]])
            for p in sorted(glob.glob(os.path.join(k, "*.png")))
            if not p.endswith("-landscape.png") and os.path.basename(p).split(".")[0] in temiz]


def wang_ciftleri(bolum="train"):
    k = os.path.join(VERI, "Wang2023_CizikLensKoruyucu")
    out = []
    for p in sorted(glob.glob(os.path.join(k, f"{bolum}_in", "*"))):
        t = os.path.join(k, f"{bolum}_ref", os.path.basename(p))
        if os.path.exists(t):
            # Yayınlanan arşivde train_in/train_ref ters: train_ref bozuk, train_in temiz
            # (970 çiftin %98'inde train_in daha kontrastlı; test bölümü doğru yönde).
            out.append((t, p) if bolum == "train" else (p, t))
    return out


SIDL_TURLER = ["clean", "dust", "finger", "mixed", "scratch", "water"]


def sidl_ciftleri(bolum="train", turler=None):
    """SIDL yamaları: <bolum>/<tur>/<zorluk>/input|target/CaseXXX_T_NNN.png -> (kirli, temiz, tur, zorluk)."""
    k = os.path.join(VERI, "Choi2025_SIDL", bolum)
    out = []
    for t in (turler or SIDL_TURLER):
        # val/test: <tur>/<zorluk>/input ; train: <tur>/input (zorluk klasörü yok)
        yollar = glob.glob(os.path.join(k, t, "*", "input", "*.png")) + glob.glob(os.path.join(k, t, "input", "*.png"))
        for p in sorted(yollar):
            ust = os.path.dirname(os.path.dirname(p))
            h = os.path.join(ust, "target", os.path.basename(p))
            if os.path.exists(h):
                out.append((p, h, t, os.path.basename(ust) if os.path.basename(ust) != t else ""))
    return out


def sidl_bolumleri(turler=None):
    """(egitim, degerlendirme) SIDL çiftleri. train/ çıkarılmışsa train + val; çıkarılmamışsa val seti
    sahne (CaseXXX) bazında bölünür: sahnelerin 1/5'i değerlendirmeye ayrılır, aynı sahne iki tarafta olmaz."""
    tr, val = sidl_ciftleri("train", turler), sidl_ciftleri("val", turler)
    if tr:
        return tr, val
    sahne = lambda c: os.path.basename(c[0]).split("_")[0]
    sahneler = sorted({sahne(c) for c in val})
    ayri = set(sahneler[::5])
    return [c for c in val if sahne(c) not in ayri], [c for c in val if sahne(c) in ayri]


class CiftVeri(Dataset):
    """Her erişimde bir görüntü çiftini okur ve `parca` adet rastgele kırpma döndürür
    (büyük PNG'yi çözme maliyetini birden fazla örneğe yaymak için)."""

    def __init__(self, ciftler, kirp=128, parca=4, maske=False, max_kenar=None):
        self.c, self.k, self.parca, self.maske, self.max_kenar = ciftler, kirp, parca, maske, max_kenar

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        c = self.c[i]
        a, b = oku(c[0], self.max_kenar), oku(c[1])
        if b.shape != a.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        if min(a.shape[:2]) < self.k:  # kırpmadan küçük görüntüler (ör. OpenRR'da 238×181) büyütülür
            s = self.k / min(a.shape[:2])
            boyut = (max(self.k, round(a.shape[1] * s)), max(self.k, round(a.shape[0] * s)))
            a, b = (cv2.resize(x, boyut, interpolation=cv2.INTER_CUBIC) for x in (a, b))
        H, W = a.shape[:2]
        k = min(self.k, H, W)
        ka, kb, km = [], [], []
        for _ in range(self.parca):
            y, x = random.randint(0, H - k), random.randint(0, W - k)
            pa, pb = a[y:y + k, x:x + k], b[y:y + k, x:x + k]
            if random.random() < 0.5:
                pa, pb = pa[:, ::-1], pb[:, ::-1]
            ka.append(tensor(pa)); kb.append(tensor(pb))
            if self.maske:
                km.append(torch.from_numpy(kaba_maske(pa, pb)[None].astype(np.float32)))
        out = {"kirli": torch.stack(ka), "temiz": torch.stack(kb)}
        if self.maske:
            out["maske"] = torch.stack(km)
        return out


# ------------------------------------------------------------------ eğitim döngüsü
def rapor_yaz(anahtar, deger):
    os.makedirs(AGIRLIK, exist_ok=True)
    r = json.load(open(RAPOR, encoding="utf-8")) if os.path.exists(RAPOR) else {}
    r[anahtar] = deger
    json.dump(r, open(RAPOR, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def egit(ad, model, veri, adim_fn, sure_dk, lr, batch, lr_min=1e-6, betas=(0.9, 0.999),
         workers=4, kayit_dk=10, amp=True, log_adim=50, ornekleyici=None):
    """Zaman bütçeli eğitim. Kosinüs öğrenme oranı zamanla azalır. agirliklar/<ad>.pt dosyasına
    düzenli kaydeder; yeniden çalıştırılırsa kaldığı yerden devam eder, bitmişse atlar."""
    os.makedirs(AGIRLIK, exist_ok=True)
    yol = os.path.join(AGIRLIK, f"{ad}.pt")
    model.to(CIHAZ).train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, betas=betas)
    durum = {"adim": 0, "gecen_sn": 0.0, "bitti": False}
    if os.path.exists(yol):
        ck = torch.load(yol, map_location=CIHAZ, weights_only=True)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        durum.update(ck.get("durum", {}))
        if durum.get("bitti"):
            print(f"[{ad}] zaten eğitilmiş, atlanıyor.", flush=True)
            return model
        print(f"[{ad}] {durum['adim']}. adımdan devam ediliyor.", flush=True)

    def kaydet(bitti=False):
        durum["bitti"] = bitti
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "durum": dict(durum)}, yol + ".tmp")
        os.replace(yol + ".tmp", yol)

    parca = veri.parca if hasattr(veri, "parca") else 1
    dl = DataLoader(veri, batch_size=max(1, batch // parca), shuffle=ornekleyici is None,
                    sampler=ornekleyici, num_workers=workers,
                    drop_last=True, persistent_workers=workers > 0, pin_memory=CIHAZ == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp and CIHAZ == "cuda")
    toplam = sure_dk * 60
    t0 = time.time() - durum["gecen_sn"]
    son_kayit, son_log, kayiplar = time.time(), time.time(), []
    print(f"[{ad}] eğitim başladı: {len(veri)} çift, bütçe {sure_dk} dk, cihaz {CIHAZ}", flush=True)
    try:
        while True:
            for b in dl:
                b = {k: v.to(CIHAZ, non_blocking=True).flatten(0, 1) for k, v in b.items()}
                frac = min((time.time() - t0) / toplam, 1.0)
                for g in opt.param_groups:
                    g["lr"] = lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * frac))
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp and CIHAZ == "cuda"):
                    kayip = adim_fn(model, b)
                opt.zero_grad(set_to_none=True)
                scaler.scale(kayip).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                durum["adim"] += 1
                durum["gecen_sn"] = time.time() - t0
                kayiplar.append(kayip.item())
                if durum["adim"] % log_adim == 0:
                    hiz = log_adim / max(time.time() - son_log, 1e-6)
                    son_log = time.time()
                    print(f"[{ad}] adım {durum['adim']:6d} | kayıp {np.mean(kayiplar[-log_adim:]):.4f} | "
                          f"lr {opt.param_groups[0]['lr']:.2e} | {durum['gecen_sn'] / 60:5.1f}/{sure_dk} dk | "
                          f"{hiz:.1f} adım/sn", flush=True)
                if time.time() - son_kayit > kayit_dk * 60:
                    kaydet(); son_kayit = time.time()
                if durum["gecen_sn"] >= toplam:
                    kaydet(bitti=True)
                    print(f"[{ad}] bitti: {durum['adim']} adım.", flush=True)
                    return model
    except KeyboardInterrupt:
        kaydet()
        print(f"\n[{ad}] durduruldu, {durum['adim']}. adımda kaydedildi. Aynı komutla devam eder.", flush=True)
        raise SystemExit(0)


def agirlik_yukle(model, ad):
    yol = os.path.join(AGIRLIK, f"{ad}.pt")
    if not os.path.exists(yol):
        return None
    ck = torch.load(yol, map_location=CIHAZ, weights_only=True)
    model.load_state_dict(ck["model"])
    return model.to(CIHAZ).eval()


@torch.no_grad()
def degerlendir(ad, temizle_fn, ciftler, n=40, max_kenar=None, seed=0):
    """Eğitimde görülmemiş çiftlerde girdi ve çıktı PSNR'ı. Sonuç rapor.json'a yazılır."""
    rng = random.Random(seed)
    secim = rng.sample(ciftler, min(n, len(ciftler)))
    p0, p1 = [], []
    for c in secim:
        a, b = oku(c[0], max_kenar), oku(c[1])
        if b.shape != a.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        y = temizle_fn(a)
        p0.append(psnr(a, b)); p1.append(psnr(y, b))
    sonuc = {"n": len(secim), "psnr_girdi": round(float(np.mean(p0)), 2),
             "psnr_cikti": round(float(np.mean(p1)), 2),
             "iyilesen_oran": round(float(np.mean(np.array(p1) > np.array(p0))), 2)}
    rapor_yaz(ad, sonuc)
    print(f"[{ad}] değerlendirme: {sonuc}", flush=True)
    return sonuc
