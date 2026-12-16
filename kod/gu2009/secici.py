"""
Görüntüye / girdiye göre Gu et al. (2009) yöntemlerinden uygun olanı seçen algoritma.

KARAR AĞACI
-----------
                     ┌─ kalibrasyon (desen) görüntüleri var ─────────────────► 4.2  (a, b → profil)
                     │
 girdi ──────────────┼─ ≥2 görüntü, HİZALI (aynı sahne, tripod)
                     │     ├─ f-sayıları farklı, ≥3 görüntü ─────────────────► 5.2
                     │     ├─ f-sayıları farklı, 2 görüntü, yarıçap biliniyor ► 5.1
                     │     ├─ f-sayıları farklı, 2 görüntü, yarıçap yok ─────► EKSİK BİLGİ
                     │     └─ f-sayısı aynı / bilinmiyor ─► Bölüm 5 olmaz → tek görüntü yolu
                     │
                     ├─ ≥2 görüntü, HİZASIZ, aynı boyut (aynı kamera) ───────► 4.3  (a, b → profil)
                     │
                     └─ 1 görüntü
                           ├─ kamera profili var
                           │     ├─ profilde kir yok (a≈1, b≈0) ─────────────► TEMİZ
                           │     └─ profilde kir var ────────────────────────► PROFİL (Denklem 7-8)
                           ├─ periyodik ince engel izi (tel/panjur) ─────────► DESTEKLENMİYOR (2. diyafram gerekli)
                           └─ profil yok ────────────────────────────────────► EKSİK BİLGİ

 Kir yollarında: kirli bölgeler çok farklı parlaklıkta arka planları örtüyorsa ► 4.3.1 (w = 0.3)
 Tüm yollarda sonrası (Bölüm 6): tamamen kapalı pikseller → inpainting, 1/a gürültüsü → bilateral filtre

Not: Makale, rastgele TEK bir fotoğrafta kiri körlemesine bulan bir yöntem önermez.
Kendi iş akışı: a ve b kamera başına BİR KEZ çıkarılır (4.2 / 4.3), sonra her tek fotoğraf
bu profille temizlenir. "Fotoğrafta kir var mı?" kararını tek görüntüden vermek,
projenin öğrenme tabanlı sınıflandırıcı adımına bırakılmıştır.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import yontemler as Y
from . import analiz as A

KODLAR = {
    "4.2": "Kalibrasyonlu kir temizleme (Bölüm 4.2)",
    "4.3": "Kalibrasyonsuz kir temizleme, çok kare (Bölüm 4.3)",
    "profil": "Kayıtlı kamera profiliyle tek görüntü temizleme (Bölüm 4.2/4.3 son adımı, Denklem 7-8)",
    "5.1": "İnce engel kaldırma, iki diyafram, bilinen derinlik (Bölüm 5.1)",
    "5.2": "İnce engel kaldırma, üç diyafram, bilinmeyen derinlik (Bölüm 5.2)",
    "temiz": "Kamera profilinde kir yok, görüntü değiştirilmedi",
    "desteklenmiyor": "Tek görüntüde ince engel: makale yöntemi uygulanamaz",
    "eksik-bilgi": "Seçilen yöntem için ek bilgi / görüntü gerekli",
}

PERIYODIK_ESIK = 100.0      # tepe skoru
PERIYODIK_PAY_ESIK = 0.05   # tepe enerji payı


@dataclass
class Girdi:
    goruntuler: list                      # list[A.Goruntu]
    kalibrasyon: list | None = None       # desen fotoğrafları (4.2)
    f_sayilari: list | None = None        # EXIF yoksa elle: [5.6, 2.8, ...]
    yaricaplar_px: list | None = None     # 5.1 için engel bulanıklık yarıçapları [r1, r2] (px)
    profil: tuple | None = None           # (a, b) - daha önce 4.2/4.3 ile çıkarılmış


@dataclass
class Plan:
    kod: str
    gerekce: list = field(default_factory=list)
    uyarilar: list = field(default_factory=list)
    parametreler: dict = field(default_factory=dict)

    @property
    def ad(self):
        return KODLAR[self.kod]

    def __str__(self):
        s = [f"SEÇİLEN YÖNTEM: [{self.kod}] {self.ad}", "Gerekçe:"]
        s += [f"  - {g}" for g in self.gerekce]
        if self.uyarilar:
            s.append("Uyarılar / öneriler:")
            s += [f"  ! {u}" for u in self.uyarilar]
        gor = {k: v for k, v in self.parametreler.items() if not k.startswith("_")}
        if gor:
            s.append("Parametreler: " + ", ".join(f"{k}={v}" for k, v in gor.items()))
        return "\n".join(s)


@dataclass
class Sonuc:
    plan: Plan
    ciktilar: list                        # temizlenmiş görüntüler (float32 RGB)
    haritalar: dict = field(default_factory=dict)   # a, b, beta, c, ...


# --------------------------------------------------------------------------
def _f_sayilari(girdi: Girdi):
    if girdi.f_sayilari:
        return [float(f) for f in girdi.f_sayilari]
    fs = [g.f_sayisi for g in girdi.goruntuler]
    return fs if all(f is not None for f in fs) else None


def profil_kirli_mi(a, b, a_esik: float = 0.95, b_esik: float = 0.02, alan_esik: float = 0.002):
    """Profilde anlamlı zayıflatma ya da saçılma olan alan oranı."""
    a2 = Y.to_gray(a) if a.ndim == 3 and a.shape[2] == 3 else (a[..., 0] if a.ndim == 3 else a)
    b2 = Y.to_gray(b) if b.ndim == 3 and b.shape[2] == 3 else (b[..., 0] if b.ndim == 3 else b)
    alan = float(np.mean((a2 < a_esik) | (b2 > b_esik)))
    return alan > alan_esik, alan


def _tek_goruntu_plani(girdi: Girdi, on: list) -> Plan:
    I = girdi.goruntuler[0].veri
    if girdi.profil is not None:
        a, b = girdi.profil
        if a.shape[:2] != I.shape[:2]:
            return Plan("eksik-bilgi", on + [f"Profil boyutu {a.shape[:2]} ile görüntü boyutu {I.shape[:2]} "
                                             "uyuşmuyor; profil aynı kamera ve aynı çözünürlükle çıkarılmalı."])
        kirli, alan = profil_kirli_mi(a, b)
        if not kirli:
            return Plan("temiz", on + [f"Kamera profilinde kirli alan %{100*alan:.2f}: lens temiz."],
                        parametreler={"kirli_alan_%": round(100 * alan, 2)})
        a2 = a[..., 0] if a.ndim == 3 else a
        duz, oran = A.aydinlatma_duzensiz_mi(I, (a2 < 0.8).astype(np.float32))
        p = Plan("profil", on + [f"Kayıtlı kamera profili var (kirli alan %{100*alan:.1f}). Makaleye göre a ve b "
                                 "bir kez çıkarıldıktan sonra her tek görüntü yalnızca c tahminiyle temizlenir.",
                                 "c* = argmin ||∇I0||₁ (Denklem 7), I0 = (I − c·b)/a (Denklem 8)."],
                 parametreler={"kirli_alan_%": round(100 * alan, 1), "w": 0.3 if duz else 0.0})
        if duz:
            p.gerekce.append(f"Kirli bölgelerin arkasındaki parlaklık oranı {oran:.1f} > 2.5 → "
                             "Bölüm 4.3.1 genişletilmiş model (w = 0.3).")
        return p

    skor, pay = A.periyodik_engel_skoru(I)
    if skor > PERIYODIK_ESIK and pay > PERIYODIK_PAY_ESIK:
        return Plan("desteklenmiyor",
                    on + [f"Fourier spektrumunda güçlü ve baskın periyodik tepe (skor {skor:.0f} > {PERIYODIK_ESIK:.0f}, "
                          f"enerji payı {pay:.3f} > {PERIYODIK_PAY_ESIK}): "
                          "tel örgü / panjur / perde gibi ince bir engel olabilir.",
                          "Bölüm 5.1 aynı sahnenin farklı diyaframla çekilmiş en az iki görüntüsünü ister."],
                    ["Tripodla, en az 1 stop farkla (ör. f/5.6 ve f/2.8) ikinci bir fotoğraf çekip birlikte yükleyin."],
                    {"periyodik_skor": round(skor, 1), "enerji_payi": round(pay, 3)})
    return Plan("eksik-bilgi",
                on + ["Makale, tek ve kalibrasyonsuz bir fotoğraftaki kiri bulup kaldıran bir yöntem önermez: "
                      "a ve b haritaları kamera başına bir kez çıkarılmalıdır.",
                      f"Baskın periyodik ince engel izi yok (skor {skor:.0f}, enerji payı {pay:.3f})."],
                ["Kamera profili oluşturmak için: (a) kaydırılmış siyah-beyaz desen fotoğrafları (Bölüm 4.2, "
                 "~16 adet) ya da (b) aynı kirli kamerayla çekilmiş çok sayıda farklı fotoğraf (Bölüm 4.3).",
                 "Tek fotoğrafta 'kir var mı?' kararı, projenin öğrenme tabanlı sınıflandırıcı adımında verilecek."],
                {"periyodik_skor": round(skor, 1), "enerji_payi": round(pay, 3)})


def plan_sec(girdi: Girdi) -> Plan:
    imgs = [g.veri for g in girdi.goruntuler]
    n = len(imgs)
    if n == 0:
        raise ValueError("En az bir görüntü gerekli.")

    # 1) Kalibrasyon -> 4.2
    if girdi.kalibrasyon:
        k = len(girdi.kalibrasyon)
        if any(c.veri.shape != imgs[0].shape for c in girdi.kalibrasyon):
            return Plan("eksik-bilgi", ["Kalibrasyon görüntüleri girdiyle aynı boyutta olmalı (aynı kamera, aynı ayar)."])
        p = Plan("4.2", [f"{k} kalibrasyon (desen) görüntüsü verildi → a = Imax − Imin, b = Imin (Denklem 6).",
                         "Her girdi için c, gradyan seyrekliğiyle bulunur (Denklem 7). a, b profil olarak saklanabilir."])
        if k < 2:
            p.uyarilar.append("Makale en az 2 (pratikte ~16) kaydırılmış desen görüntüsü öneriyor.")
        return p

    # 2) Çok görüntü
    if n >= 2:
        hizali, kaymalar = A.hizali_mi(imgs)
        if hizali:
            fs = _f_sayilari(girdi)
            on = [f"{n} görüntü aynı sahneye ait ve hizalı (en büyük kayma "
                  f"{max(np.hypot(d[0], d[1]) for d in kaymalar):.2f} px)."]
            if fs and len(set(fs)) == n:
                sira = [int(i) for i in np.argsort(fs)[::-1]]      # büyük f-sayısı (küçük diyafram) önce
                on.append("f-sayıları farklı: " + ", ".join(f"f/{fs[i]:g}" for i in sira) +
                          " → engel her görüntüde farklı bulanık (Bölüm 5).")
                uyar = []
                oranlar = [fs[sira[i]] / fs[sira[i + 1]] for i in range(len(sira) - 1)]
                if min(oranlar) < np.sqrt(2) - 1e-3:
                    uyar.append("Bölüm 6 kuralı r2 ≥ √2·r1 sağlanmıyor (diyaframlar arası < 1 stop): "
                                "halkalanma (ringing) artefaktları oluşabilir.")
                if n >= 3:
                    return Plan("5.2", on + ["≥3 diyafram → derinlik bilinmeden bulanıklık ölçeği blok blok aranır."],
                                uyar, {"sira": sira[:3], "f_sayilari": [fs[i] for i in sira[:3]]})
                if girdi.yaricaplar_px:
                    r = sorted(float(x) for x in girdi.yaricaplar_px)
                    if r[1] < np.sqrt(2) * r[0]:
                        uyar.append("r2 < √2·r1: iki çekirdek birbirine çok yakın (Bölüm 6).")
                    return Plan("5.1", on + [f"Bulanıklık yarıçapları: r1={r[0]:g}px, r2={r[1]:g}px → pillbox "
                                             "çekirdekleri, sabit nokta iterasyonu (Denklem 14-16)."],
                                uyar, {"sira": sira, "r1": r[0], "r2": r[1]})
                return Plan("eksik-bilgi", on + ["5.1 için engelin bulanıklık yarıçapı (veya engel/sahne derinliği) "
                                                 "bilinmeli; verilmedi."],
                            ["Küçük diyafram görüntüsündeki engel bulanıklık yarıçapını piksel olarak girin "
                             "(r2 = r1·N1/N2 otomatik hesaplanır) ya da üçüncü bir diyaframla çekim ekleyin (5.2)."])
            on.append("Ancak f-sayıları aynı ya da EXIF'te yok → Bölüm 5 uygulanamaz.")
            p = _tek_goruntu_plani(girdi, on)
            p.uyarilar.append("Yalnızca ilk görüntü dikkate alındı. Farklı diyaframlıysa f-sayılarını elle girin.")
            return p
        if all(im.shape == imgs[0].shape for im in imgs):
            p = Plan("4.3", [f"{n} görüntü aynı boyutta ama farklı sahneler (hizasız) → aynı kirli kameradan "
                             "bir koleksiyon kabul edildi.",
                             "a = Avg|∇I| / Avg|∇I0|, b = Avg(I) − Avg(I0)·a (Denklem 9-11); "
                             "c her kare için ayrı (Denklem 7). a, b profil olarak saklanabilir."])
            if n < 50:
                p.uyarilar.append(f"Yalnızca {n} kare var; makale 7200 kare kullandı. Az karede doğal görüntü "
                                  "istatistiği varsayımı zayıflar, a ve b gürültülü olabilir.")
            return p
        p = _tek_goruntu_plani(girdi, [f"{n} görüntü farklı boyutlarda → ortak kamera varsayılamaz."])
        p.uyarilar.append("Yalnızca ilk görüntü dikkate alındı.")
        return p

    # 3) Tek görüntü
    return _tek_goruntu_plani(girdi, ["Tek görüntü."])


# --------------------------------------------------------------------------
def _kir_temizle(I, a, b, w):
    c = Y.estimate_c(I, a, b, w=w)
    I0 = Y.remove_dirt(I, a, b, c, w=w)
    a2 = a[..., 0] if a.ndim == 3 else a
    if a.ndim == 3 and a.shape[2] == 3:
        a2 = Y.to_gray(a)
    I0 = Y.suppress_noise(I0, a2)                                 # Bölüm 6
    I0 = Y.fill_holes(I0, a2 < 0.08)                              # Bölüm 6
    return I0, c


def _kir_toplu(imgs, a, b):
    outs, cs, ws = [], [], []
    a2 = Y.to_gray(a) if a.ndim == 3 and a.shape[2] == 3 else (a[..., 0] if a.ndim == 3 else a)
    for I in imgs:
        duz, _ = A.aydinlatma_duzensiz_mi(I, (a2 < 0.8).astype(np.float32))
        w = 0.3 if duz else 0.0
        I0, c = _kir_temizle(I, a, b, w)
        outs.append(I0)
        cs.append(c)
        ws.append(w)
    return outs, cs, ws


def calistir(girdi: Girdi, plan: Plan | None = None) -> Sonuc:
    plan = plan or plan_sec(girdi)
    imgs = [g.veri for g in girdi.goruntuler]
    H = {}

    if plan.kod in ("temiz", "desteklenmiyor", "eksik-bilgi"):
        return Sonuc(plan, [imgs[0]], H)

    if plan.kod in ("4.2", "4.3", "profil"):
        if plan.kod == "4.2":
            a, b = Y.estimate_ab_calibration([c.veri for c in girdi.kalibrasyon])
        elif plan.kod == "4.3":
            a, b = Y.estimate_ab_collection(imgs)
        else:
            a, b = girdi.profil
            imgs = imgs[:1]
        outs, cs, ws = _kir_toplu(imgs, a, b)
        H.update(a=a, b=b, c=cs, w=ws)
        return Sonuc(plan, outs, H)

    if plan.kod == "5.1":
        i1, i2 = plan.parametreler["sira"][:2]
        k1 = Y.pillbox_kernel(plan.parametreler["r1"])
        k2 = Y.pillbox_kernel(plan.parametreler["r2"])
        I0, beta, hist = Y.remove_occluder_two(imgs[i1], imgs[i2], k1, k2, return_history=True)
        I0 = Y.fill_holes(I0, beta < 0.1)                          # Bölüm 6: siyah delikler
        H.update(beta=beta, hata_gecmisi=hist)
        return Sonuc(plan, [I0], H)

    if plan.kod == "5.2":
        s = plan.parametreler["sira"]
        I0, beta, s_map = Y.remove_occluder_three(imgs[s[0]], imgs[s[1]], imgs[s[2]],
                                                  plan.parametreler["f_sayilari"])
        I0 = Y.fill_holes(I0, beta < 0.1)
        H.update(beta=beta, olcek_haritasi=s_map)
        return Sonuc(plan, [I0], H)

    raise ValueError(plan.kod)


def girdiyi_tamamla(girdi: Girdi) -> Girdi:
    """5.1 için yalnızca r1 verildiyse r2'yi f-sayısı oranından hesaplar: r ∝ diyafram çapı ∝ 1/N."""
    fs = _f_sayilari(girdi)
    if girdi.yaricaplar_px and len(girdi.yaricaplar_px) == 1 and fs and len(fs) == 2:
        r1 = float(girdi.yaricaplar_px[0])
        girdi.yaricaplar_px = [r1, r1 * max(fs) / min(fs)]
    return girdi
