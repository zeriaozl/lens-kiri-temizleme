# Makale Analizi: Veri Setleri ve Yöntemler

Proje hedefi: Görüntüde cam/lens kirliliği var mı tespit et → leke / damla / çizik bölgesini bul → arka planı geri kazan → web arayüzü.

---

## 1. Gu, Ramamoorthi, Belhumeur, Nayar — *Removing Image Artifacts Due to Dirty Camera Lenses and Thin Occluders* (SIGGRAPH Asia 2009)

**Projeye en yakın klasik (fizik tabanlı) yöntem. Ana makale olarak önerilen.**

### Görüntü oluşum modeli
Kamera ile sahne arasındaki ara katman (kir, toz, parmak izi, yağmur kalıntısı, tel örgü) ışığı hem **zayıflatır** hem de **saçar**:

```
I = I0 · (α * k) + Iα * k                         (1)
```
- `I0`: temiz sahne, `α ∈ [0,1]`: geçirgenlik (0 = tamamen kapalı)
- `k`: kir katmanının bulanıklık (defocus) çekirdeği, `Iα`: katmanın kendi saçtığı ışık

Lens kiri için sadeleştirilmiş hali:
```
I(x,y) = I0(x,y) · a(x,y) + c · b(x,y)            (5)
a = α*k  (zayıflatma haritası),  b = f(α)*k  (saçılma haritası),  c = dış aydınlatma toplamı (RGB, sahneye bağlı)
```
Kritik gözlem: Kir lensin çok yakınında olduğu için çok bulanıktır → `a` ve `b` **düşük frekanslıdır**, sahnenin yüksek frekansları (kenarlar) kısmen korunur → piksel bazında geri kazanım mümkün (inpainting'den farklı).

### Yöntem A — Kalibrasyonlu
1. Kaydırılmış siyah-beyaz desen (dama tahtası/şerit) fotoğrafları çek (makalede 16 adet).
2. `a = Imax − Imin`, `b = Imin` (piksel bazında maks/min).
3. Yeni görüntü için `c`'yi gradyan seyrekliğiyle bul:
   `c* = argmin_c ||∇I0||₁`,  `I0 = (I − c·b) / a`   (R/G/B ayrı ayrı)
4. Temiz görüntü `I0 = (I − c*·b) / a`.

### Yöntem B — Kalibrasyonsuz (aynı kirli kamerayla çekilmiş çok sayıda kare)
1. Tüm karelerin ortalaması `Avg(I)` ve gradyan ortalaması `Avg(|∇I|)`.
2. Doğal görüntü istatistiği: temiz görüntülerin ortalaması pürüzsüzdür → `Avg(I0)` ve `Avg(|∇I0|)`'ı 3. derece 2B polinomla, RANSAC tarzı (üst %50 piksel, %10 eşik, 100–200 iterasyon) uydur; kirli pikseller "outlier" çıkar.
3. `a = Avg(|∇I|) / Avg(|∇I0|)`,  `b = Avg(I) − Avg(I0)·a`
4. Her kare için `c*`'yi denklem (7) ile bul.
5. Düzensiz aydınlatma için: `I0 = (I − c·b) / (a + w·b)`, `w ≈ 0.2–0.8`.

### Yöntem C — İnce engeller (tel, panjur): farklı diyaframlı 2 veya 3 görüntü, sabit nokta iterasyonu + Wiener filtresi (λ = 0.01).

### Veri
- **Hazır/indirilebilir veri seti yok.** Kendi çekimleri: Canon EOS 20D (16 kalibrasyon görüntüsü), Panasonic kamera ile 5 dk video (7200 kare, 1280×720, parmak izi + toz + **yağmur damlası kalıntısı**), 1800×1500 engel görüntüleri.

### Sınırlamalar
- Gürültü `1/a` kadar büyür (sonrasında bilateral filtre önerilir).
- Lens flare (güçlü ışık kaynağı) ve kalın engellerde başarısız.
- **Tek bir yüklenen fotoğraf** için doğrudan çalışmaz: ya kalibrasyon ya da aynı kameradan çok kare gerekir. Web uygulamasında bu önemli bir kısıt.

---

## 2. Wang, Wan, Yang, Wen, Chau, Kot — *Removing Image Artifacts From Scratched Lens Protectors* (arXiv 2302.05746, ISCAS 2023)

**Projeye en yakın derin öğrenme yöntemi + gerçek, indirilebilir eşli veri seti.**

### Veri seti ✅ (indirilebilir)
- **1251 eşli görüntü** (`xd` = çizik koruyuculu, `xgt` = sağlam koruyuculu): **970 eğitim / 281 test**.
- İç/dış mekân, farklı ışık koşulları; flare bölgeleri için maske (flare map) çıkarılmış.
- İndirme:
  - Düzeltilmiş zip: https://github.com/wyf0912/flare-removal/releases/download/dataset/updated.zip
  - Google Drive: https://drive.google.com/drive/folders/1jP_Mny_-Qw6qjWUdWokzyFmIHkdHJq7W
- Lisans: yalnızca ticari olmayan kullanım. Repoda **eğitim kodu ve hazır ağırlık yok**, modeli kendimiz yazmamız gerekecek.

### Flare maskesi üretimi (otomatik etiketleme)
```
l(x) = µ(x) − ψ(µ(x))                       µ: gri ton, ψ: ortalama havuzlama
f = ( T((l(xd) − l(xgt)) ⊙ µ(xd)) ⊖ B ) ⊕ B  ⊖/⊕: erozyon/genişleme (açma)
T(x) = 1 eğer x > 0.002, değilse 0
```
Bu, bizim **leke/damla maskesi** üretimimiz için de doğrudan uyarlanabilir (kirli–temiz çiftten fark → eşik → morfoloji).

### Ağ mimarisi
1. **Flare extractor (U-Net):** `M = G_flare(xd)` → artefakt bölgesi maskesi (bizdeki "leke/damla tespiti" adımı).
2. **Flare attention module:** Maskeli bölgedeki eksik pikselleri görüntünün başka yerlerindeki benzer özelliklerden doldurur (kosinüs benzerliği + softmax, contextual attention):
   `z' = Deconv(w, z) ⊙ M + z ⊙ (1 − M)`
3. **Co-occurring Refinement Module (CRM):** Residual blok + **CBAM** (kanal + uzamsal dikkat) → pus/bulanıklık benzeri hafif artefaktlar; **SFT katmanı** `z' = γ(M)·z + β(M)` ile maske rehberliği.
4. Spatial pyramid pooling → konv → temiz görüntü.

### Kayıp fonksiyonu
`L = 1·L1 + 1·||M − M*||² + 0.002·L_adv` (GAN ayırt edici ile)

### Sonuçlar (test seti)
| Yöntem | PSNR↑ | SSIM↑ | LPIPS↓ |
|---|---|---|---|
| Girdi (işlenmemiş) | 17.94 | 0.6625 | 0.3232 |
| Pix2Pix | 19.14 | 0.7897 | 0.1793 |
| MPRNet (yeniden eğitilmiş) | 20.04 | 0.7037 | 0.3549 |
| CTSDG (inpainting) | 22.17 | 0.8176 | 0.2201 |
| **Önerilen** | **23.43** | **0.8640** | **0.0927** |

Ablasyon: maske çıkarıcı olmadan PSNR 22.17'ye düşüyor → **önce tespit, sonra onarım** yaklaşımı işe yarıyor. Bu, bizim proje akışımızla birebir örtüşüyor.

---

## 3. Watanabe & Nayar — *Minimal Operator Set for Passive Depth from Defocus* (CVPR 1996)

**Destekleyici/teorik makale. Doğrudan görüntü temizleme yapmaz.**

### Yöntem
- Farklı odakta çekilmiş 2 görüntüden (uzak odaklı `i1`, yakın odaklı `i2`) derinlik çıkarır.
- Bulanıklık modeli: **pillbox** (silindir) çekirdeği; Fourier'de Bessel fonksiyonu `J1`.
- Normalize oran: `M/P = (I2 − I1) / (I2 + I1)` → dokudan bağımsız, derinliğe monoton bağlı.
- `M/P` rasyonel polinomla modellenir: `G_M1·m = G_P1·p·β + G_P2·p·β³`
- Toplam **5 konvolüsyon**: ön-filtre + 3 adet 7×7 "rational operator" (çekirdek değerleri makalede, Şekil 5) → Newton-Raphson ile derinlik `β`.
- Doğruluk: nesne mesafesinin %0.5–1.2'si.

### Veri
- **İndirilebilir veri seti yok.** Sentetik eğik düzlem (10 farklı doku şeridi, 640×480) + SONY XC77 ile gerçek çekimler.

### Projedeki rolü
- Gu et al.'ın kir modelindeki `k` (defocus çekirdeği) ve "kir neden bulanık görünür" açıklamasının teorik temeli (Gu et al. bu makaleye atıf yapıyor).
- Raporda "lens önündeki leke neden düşük frekanslı?" sorusunu açıklamak için kullanılabilir. Pillbox çekirdeği **sentetik kir/damla üretirken** kullanılabilir.
- Tek görüntülü web uygulamasında doğrudan uygulanamaz (iki farklı odaklı görüntü gerekir).

---

## 4. Torralba, Fergus, Freeman — *80 Million Tiny Images* (TPAMI 2008)

**Veri seti makalesi; temizleme yöntemi içermez.**

### Veri seti
- 79.302.017 adet **32×32 renkli** görüntü, WordNet'teki 75.062 isimle zayıf etiketli, 7 arama motorundan toplanmış (~760 GB).
- **Durum: ⚠️ MIT tarafından 2020'de geri çekildi** (etiketlerde saldırgan/uygunsuz içerik tespit edildiği için). Resmî sayfada artık indirilecek dosya yok. **Kullanmamalıyız.**
- Alt kümesi olan **CIFAR-10/100** hâlâ yasal olarak kullanılabilir.

### Yöntem
- SSD tabanlı en yakın komşu arama (`D_ssd`, kaydırmalı `D_shift`, çarpıtmalı `D_warp`), WordNet ağacı üzerinden oylama ile sınıflandırma.
- 32×32 çözünürlüğün sahne/nesne tanıma için yeterli olduğunu insan deneyleriyle gösteriyor.

### Projedeki rolü
- Gu et al. Yöntem B'deki "doğal görüntülerin ortalaması pürüzsüzdür" varsayımının kaynağı (bu makaleye atıf yapılıyor).
- "Görüntüde cam/kir var mı?" sınıflandırıcısı için **düşük çözünürlüklü global özelliklerin yeterli olduğu** fikrini destekler → hafif bir sınıflandırıcı (küçük CNN, küçültülmüş girdi) gerekçelendirilebilir.

---

## 5. Hao, You, Li, Li, Lu — *Learning From Synthetic Photorealistic Raindrop for Single Image Raindrop Removal* (arXiv 2609.37870; aslen ICCV Workshops 2019)

**Yağmur damlası kısmı için en doğrudan makale. Tek görüntüyle çalışıyor → web uygulamasına uygun.**

### Damla görüntü modeli
```
O = (1 − M)·B + R          O: damlalı görüntü, M: ikili damla maskesi, B: temiz arka plan, R: damla katmanı
```

### Veri seti: fizik tabanlı sentetik üretim (ışın izleme)
- Sahne: kamera orijinde, cam düzlemi `N` cm, arka plan düzlemi `T` cm ileride, cam eğimi `ψ`.
- Damla = **küresel başlık**: küre yarıçapı `r` ve cam ile temas açısı `τ`.
- Her piksel için ışın izlenir:
  - Damladan geçmeyen ışın → piksel aynen kalır.
  - Damladan geçen ışın → iki kez kırılır (Snell yasası), arka planda vurduğu nokta pikselin yeni değeri olur.
  - Tam iç yansıma oluşursa → piksel siyah (damla kenarındaki "koyu bant").
- Damla bölgeleri **disk bulanıklık çekirdeği** (çap 7–20 piksel) ile bulanıklaştırılır (kamera arka plana odaklı).
- Parametreler: `N ∈ [20, 40]`, `T ∈ [800, 1500]`, `r ∈ [0.8, 1.5]`, `ψ, τ ∈ [30°, 45°]`, görüntü başına 50–70 damla.
- Arka plan: **Cityscapes** (şehir/sürüş sahneleri). ~**30.000 eğitim + 1525 test** görüntüsü, **piksel düzeyinde damla maskesiyle** birlikte.
- **Durum:** ⚠️ Makalede indirme linki yok. Ama üretim yöntemi ve tüm parametreleri tam olarak verilmiş → **kendi temiz görüntülerimizle aynı veri setini üretebiliriz.** (Cityscapes'i indirmek için ücretsiz kayıt gerekiyor; istenirse başka temiz fotoğraflar da kullanılabilir.)

### Ağ mimarisi (3 alt ağ)
1. **Damla tespit ağı (RDN):** 5 konv + 6 bottleneck residual blok (64↔256 kanal), sadece 1 kez yarıya küçültme (damla maskesinde anlamsal bilgi az, konum hassasiyeti önemli). Çıkış: sigmoid ile olasılık maskesi.
   `L_det = ikili çapraz entropi (BCE)`
2. **Damla bölgesi onarım ağı (3RN):** Aynı yapı, 8 residual blok. Girdi 4 kanal: RGB + kenar görüntüsü
   `E(x,y) = ¼ Σ_c (|R(x,y)−R(x+1,y)| + |R(x,y)−R(x−1,y)| + |R(x,y)−R(x,y+1)| + |R(x,y)−R(x,y−1)|)`
   `L_rec = (1/n) Σ λ_i |I_i − Î_i|`, damla pikselinde `λ = 20`, diğerlerinde `1`
3. **İyileştirme ağı (RFN):** 2 konv + 2 residual blok. Girdi harmanlanmış görüntü:
   `B = M̂·Î + (1 − M̂)·R`
   `L_ref = 0.3·(1 − SSIM) + 0.7·L1`
- **Genişletilmiş maske:** Tespit ağı damla kenarlarını kaçırdığı için maskeye **morfolojik genişletme (dilation)** uygulanıyor → en büyük kazanç bu adımdan geliyor.

### Eğitim
- İki aşama: önce RDN ve 3RN ayrı ayrı, sonra ikisi dondurulup sadece RFN eğitiliyor.
- 256×512 görüntülerden rastgele 100×100 kırpma + yatay çevirme, batch 32, Adam (lr 1e-3 → 1e-4), 50 epoch, TensorFlow, TITAN Xp 12 GB.
- Hız: 256×512 görüntü için **~70 ms** (GPU).

### Sonuçlar
| Yöntem | Sentetik PSNR / SSIM | Qian veri seti PSNR / SSIM |
|---|---|---|
| Eigen (3 katmanlı CNN) | 29.02 / 0.9560 | 28.59 / 0.6726 |
| Pix2Pix | 31.00 / 0.9471 | 30.14 / 0.8299 |
| Qian (Attentive GAN) | 37.79 / 0.9692 | **30.82** / 0.9050 |
| Sadece 3RN | 37.73 / 0.9852 | 29.28 / 0.9016 |
| 3RN + RDN + RFN | 39.24 / 0.9848 | — |
| **Tam model (genişletilmiş maske)** | **41.29 / 0.9921** | 30.17 / **0.9128** (kaba maskeyle) |

- Damla tespiti: piksel düzeyinde **AP = 0.9973** (sentetik veride).
- Gerçek veride (Qian) maske olmadığı için **kaba maske = |damlalı − temiz| farkı** ile eğitilmiş ve yine rekabetçi sonuç almış. Bu, bizim de gerçek eşli veriden maske üretmemiz için doğrudan uygulanabilir (Wang et al.'ın yöntemine benziyor).

### Projedeki rolü
- **Damla tespit + onarım mimarisi olarak doğrudan kullanılabilir.** Wang et al. ile aynı "önce maske, sonra onarım" mantığı; hatta daha basit ve hızlı.
- Sentetik veri üretici, Gu et al. modeliyle birlikte kendi eğitim verimizi üretmemizi sağlar.

---

## 6. Hamzeh & Rawashdeh — *A Review of Detection and Removal of Raindrops in Automotive Vision Systems* (J. Imaging 2021, 7, 52)

**Derleme (survey) makalesi. Kendi yöntemi ve veri seti yok; alanın haritasını çıkarıyor. Raporun "literatür taraması" bölümü için çok değerli.**

### Kapsadığı yöntem grupları

**a) Damla modelleri (Bölüm 3)**
| Model | Fikir | Zayıflık |
|---|---|---|
| Eigendrops (Kurihata) | Damla yamalarına PCA → özvektör alt uzayı | Kamera cama odaklı olmalı |
| Declivity (Fouad) | Damla = karanlık-aydınlık-karanlık yoğunluk profili | Bu profil her zaman geçerli değil |
| RIGSEC (Halimeh & Roser) | Damla = dışbükey mercek; Snell + Fresnel ile ışın izleme | Doğru ama hesaplama maliyeti yüksek |
| CGI su damlası (Stuppacher) | Yükseklik haritası + yerçekimi ile damla akışı | Oyun/CGI amaçlı, sentetik veri için uygun |
| Bézier eğrisi (Roser) | Damla profili = 2 dik Bézier eğrisi (temas açıları, çap) | Hacim tahmini zor |

**b) Klasik tespit/temizleme (Bölüm 4–5)**: çoklu kamera, uzay-zaman (video) analizi, **saliency haritaları** (renk + doku + Hough çember → AdaBoost, sonra isophote inpainting), sahne bölütleme, gündüz için **bulanıklık derecesi** `Db = Ie1/Ie2` (iki farklı Gauss bulanıklığında Sobel kenar gücü oranı), gece için yoğunluk eşikleme.
- Çoğu **video / çoklu kare** gerektiriyor → tek fotoğraf yüklenen web uygulaması için uygun değil.
- Tek görüntüyle çalışan klasik seçenek: **Wu et al. saliency + inpainting** (derin öğrenme olmadan bir "baseline" olarak kullanılabilir).

**c) Derin öğrenme (Bölüm 6)**
| Yöntem | Özet | Veri |
|---|---|---|
| Eigen et al. 2013 | 3 katmanlı CNN, kir + damla; kir sentezi `I' = p·α·D + (1−α)·I` | Kendi sentetik kir / püskürtülmüş su verisi |
| **Qian et al. 2018 (Attentive GAN, "DeRaindrop")** | ConvLSTM ile tekrarlı dikkat haritası + bağlamsal autoencoder + dikkatli ayırt edici. Alanın referans yöntemi | **1119 eşli görüntü** (3 mm cama su püskürtülmüş) |
| Quan et al. 2019 | Elips şekil dikkati + kanal dikkati, maskesiz | Qian (861 eğitim, 58 test) |
| Hao et al. 2019 | = 5. makale | Sentetik Cityscapes |
| Kim et al. | Raindrop-aware GAN, eşsiz (unpaired) veri, kıyı videoları | Qian + kendi |
| Alletto et al. | Uzay-zaman GAN, öz-denetimli dikkat (video) | DR(eye)VE + sentetik damla |
| Peng et al. | Eşzamanlı kanal-uzamsal dikkat + uzun/kısa atlama bağlantıları | Qian |
| Ren et al. | Ayırma-onarma-birleştirme ağı | Qian |

### Veri seti bilgisi
- **Qian et al. Raindrop veri seti** neredeyse tüm derin öğrenme yöntemlerinin ortak eğitim/test verisi. Kod ve veri: **https://github.com/rui1996/DeRaindrop** (derlemede referans olarak verilmiş).
- Ortak eleştiri: Qian verisi küçük, güneşli kampüs sahnelerinden oluşuyor, eğitim ve test birbirine çok benziyor.

### Sonuç maddeleri (projemiz için önemli olanlar)
- Yapışık damlalar düşen yağmurdan zor: kalıcı, düzensiz şekilli, kameraya yakın olduğu için **bulanık** ve geniş alan kaplıyor (Watanabe/Gu'daki defocus açıklamasıyla tutarlı).
- Klasik yöntemler varsayımlar bozulunca hızla çöküyor; **CNN/derin öğrenme en umut verici yol.**
- **PSNR/SSIM tek başına yeterli değil**, yöntemler arası farklar istatistiksel hata payında kalabiliyor → değerlendirmede LPIPS gibi algısal metrikleri ve görsel karşılaştırmayı da kullanmalıyız (Wang et al. de LPIPS kullanıyor).

---

## 7. Li & Cao — *Seeing through Unclear Glass: Occlusion Removal with One Shot* (arXiv 2509.01033, 2025)

**Projeye en geniş kapsamlı makale: kir, yağmur damlası, çamurlu su ve partikülleri tek modelle temizliyor ("all-in-one").**

### Senaryo ayrımı
- **Kirlilik (contaminant):** Cam lense yapışık, Gu et al. senaryosu.
- **Engel (obstruction):** Cam hedefe yakın, net kenarlı (yansıma, tel).
- **Örtme (occlusion, bu makale):** Cam kameradan 3–12 cm uzakta, güçlü bulanıklık. Kirin iki bölgesi var:
  - **Kısmi örtme** (kenar halkası): bulanık, arka plan kısmen görünüyor → aslında **defocus deblurring** problemi.
  - **Tam örtme** (merkez): ışık hiç geçmiyor → **inpainting** problemi.

### Görüntü modeli (Gu et al.'ın genelleştirilmiş hali)
```
I = α·(Is * h) + (1 − α)·(Io * h)                         (1)  h: defocus PSF
I ≈ Is*h + (α − 1)·Ip*h + Ic*h                            (2)  kalın örtme
I = I_N + (α − 1)·I_P + β·I_C                              (3)  birleşik model
     β = 0 ince örtme (kir), β = 1 kalın örtme (damla, çamur, partikül)
```

### Veri seti: OROS
- **Gerçek eşli veri.** Aynı özellikte iki cam (geçirgenlik %98.4, kalınlık 1 mm): biri kirletilmiş, diğeri temiz. Tripod ve uzaktan kumandayla çekilmiş.
- Kameralar: Sony A7RII + 85GM, Ricoh GR3X. Cam–lens mesafesi 3–12 cm.
- 4 alt küme: **kir** (ince), **yağmur damlası, çamurlu su, partikül** (kalın: toprak, taş parçası, yaprak/çiçek parçası, elle çizilmiş işaretler).
- **2637 eğitim + 333 test çifti**, 256×256.
- **Durum: ❌ İndirilemiyor.** Makalede "kod ve veri açık kaynak yapılacak" deniyor ama GitHub'da ve web'de link bulunamadı.

### Yöntem
- **Ana dal:** Çok ölçekli U-Net (ölçekler arası özellik tekrarı + residual öğrenme), kirli görüntüden temiz görüntü.
- **Yardımcı dal (öz-denetimli):** Kirli görüntünün kendisini yeniden oluşturuyor. Ağırlıkların çoğu paylaşılıyor.
  - Eğitimde düzenleyici (regularization) görevi görüyor.
  - Yardımcı daldan ana dala **örtme dikkat maskesi** aktarılıyor → ağ kirli bölgeye odaklanıyor (elle maske tasarlamaya gerek yok).
- **Test zamanı adaptasyonu:** Her test görüntüsü için, etiket gerekmeden yardımcı kayıpla **6 gradyan adımı** (lr 6e-6) güncelleniyor → model o görüntünün kir tipine uyum sağlıyor. **Eğitimde görmediği kir türlerinde** fark yaratıyor.
- Kayıp: `L = 0.8·L_P + 0.2·L_A`, her biri `0.9·MS-SSIM + 0.1·G·L1` (G: Gauss ağırlıkları).
- Eğitim: PyTorch, Adam (lr 1e-4), batch 30, RTX 3090.

### Sonuçlar (OROS)
| Yöntem | PSNR | SSIM |
|---|---|---|
| Girdi | 23.31 | 0.846 |
| PReNet (yağmur) | 22.80 | 0.835 |
| U-Net (deblur) | 24.70 | 0.846 |
| DeblurGAN-v2 | 28.18 | 0.857 |
| CTSDG (inpainting) | 24.96 | 0.794 |
| **Önerilen** | **29.91** | **0.879** |

- Görülmemiş tür deneyi: damla + çamur + partikülle eğitip **kir** üzerinde test → test zamanı güncellemesi sonucu iyileştiriyor.

### Projedeki rolü
- Projemizin "kir / leke / damla hepsini tek modelle" hedefiyle **birebir örtüşüyor.**
- "Kısmi örtme = deblur, tam örtme = inpainting" ayrımı, Gu et al. (piksel bazlı geri kazanım) + maskeli inpainting birleşimimizi teorik olarak destekliyor.
- Test zamanı adaptasyonu, web uygulamasında yüklenen her fotoğrafa özel ince ayar olarak eklenebilir (GPU'da birkaç saniye).
- Veri seti olmadığı için yöntemi **Wang + Qian + He verisiyle** eğitebiliriz.

---

## 8. He, Shang, Luo — *Adherent Mist and Raindrop Removal from a Single Image Using Attentive Convolutional Network* (arXiv 2009.01466; Neurocomputing 2022)

**Cam üzerindeki buğu (sis) + yağmur damlası birlikteliği. Kod ve veri açık.**

### Problem
- Sıcaklık farkıyla cama yapışan **buğu**: atmosferik pustan farklı olarak **homojen değil**, bölgesel.
- Buğu damla kenarlarını yumuşatıyor, damlalar buğuyu daha düzensiz yapıyor → ayrı ayrı (önce pus giderme sonra damla giderme) çözmek kötü sonuç veriyor (G+D: PSNR 15.12, girdiden bile kötü).
- Qian'ın maske eşiği (fark > 30) buğulu görüntülerde çalışmıyor → bu makale **elle maske/eşik kullanmıyor.**

### Veri seti ✅ (indirildi: `He2022_SisVeYagmurDamlasi/`)
- İki aynı cam panel. Birinin bir yüzüne rastgele su damlası serpiliyor, diğer yüzüne kozmetik spreyle buğu püskürtülüyor. Diğer panel temiz.
- Cam–kamera mesafesi rastgele 0.5–4 cm. Canon EOS 800D + Redmi K20 Pro telefon kamerası.
- 640×480'e yeniden boyutlandırılmış. **1248 eğitim / 156 doğrulama / 156 test** bozuk görüntü (527 temiz sahneye karşılık).
- Link: https://github.com/Da-He/mist_raindrop_removal (Apache-2.0).

### Ağ mimarisi (FFA-Net tabanlı)
- **Taban:** 6 grup × 19 temel blok = 114 blok. Her blok: yerel residual + **kanal dikkati** + **uzamsal dikkat**. Grup çıkışları birleştiriliyor, global residual bağlantı.
- **IPA (Interpolation-based Pyramid Attention) bloğu**, her gruba bir tane:
  1. Özellik haritası bilineer interpolasyonla N kez büyütülüp N kez küçültülüyor (N = 1 → 3 ölçek).
  2. Her ölçekte 2 konv → dikkat haritası.
  3. Haritalar orijinal boyuta getirilip toplanıyor → özellik haritasıyla piksel bazında çarpılıyor.
  - Fikir: Bilineer interpolasyon **alçak geçiren filtre** gibi davranır. Temiz bölgeler yüksek frekanslı, buğulu/damlalı bölgeler alçak frekanslı → dikkat kirli bölgelere yöneliyor. (Watanabe / Gu'daki "kir düşük frekanslıdır" gözlemiyle aynı mantık.)
- Kayıp: `L = 1.0·MAE + 0.04·Perceptual` (VGG16 3. blok, ImageNet ön-eğitimli).
- Eğitim: PyTorch, Adam (lr 1e-4), 240×240 yama, batch 2, çevirme + döndürme, Titan RTX.

### Sonuçlar
| Görev | Veri | Yöntem | PSNR / SSIM |
|---|---|---|---|
| Buğu + damla | Kendi verisi | Girdi | 17.84 / 0.6048 |
| | | FFA-Net (yeniden eğitilmiş) | 23.45 / 0.8056 |
| | | **Önerilen** | **24.66 / 0.8293** |
| Pus giderme | RESIDE SOTS | FFA-Net | 36.39 / 0.9886 |
| | | **Önerilen** | **40.02 / 0.9931** |
| Saf damla | Qian test_a | DeRaindrop (Qian) | **31.57** / 0.9023 |
| | | **Önerilen** | 31.33 / **0.9297** |

- Ablasyon: IPA bloğu tüm görevlerde PSNR'ı artırıyor (buğu+damla: 23.45 → 24.66).

### Projedeki rolü
- **Yeni bir kir sınıfı ekliyor: buğu.** Sınıflandırıcıyı 4 sınıfa genişletebiliriz: `temiz / damla / buğu+damla / kir-çizik`.
- Maskesiz (eşiksiz) uçtan uca onarım alternatifi. Maske çıkarmanın zor olduğu buğulu görüntülerde "önce maske" yaklaşımından daha uygun.
- IPA bloğu, kendi onarım ağımıza eklenebilecek hafif bir modül.
- Hazır kodu var (FFA-Net tabanlı) → **baseline** olarak hızlıca çalıştırılabilir.

---

## Özet Tablo

| Makale | Konu | Hazır veri seti | Projede kullanım |
|---|---|---|---|
| Gu et al. 2009 | Kirli lens / ince engel temizleme (fizik tabanlı) | ❌ Yok | Görüntü modeli `I = I0·a + c·b`, sentetik kir üretimi, klasik onarım |
| Wang et al. 2023 | Çizik lens koruyucu temizleme (derin öğrenme) | ✅ 1251 çift (970/281) | **Kir/çizik eğitim verisi**, tespit→onarım mimarisi |
| **Hao et al. 2019** | **Tek görüntüden yağmur damlası tespit + temizleme** | ⚠️ ~31.5K sentetik (link yok, **üretim yöntemi tam verilmiş**) | **Damla mimarisi + sentetik damla üretici** |
| **Hamzeh & Rawashdeh 2021** | Damla tespit/temizleme derlemesi | ❌ Kendi verisi yok; **Qian verisine işaret ediyor** | Literatür taraması, baseline seçimi, metrik eleştirisi |
| **Li & Cao 2025** | Kir + damla + çamur + partikül, tek model, test zamanı adaptasyonu | ❌ OROS (2637/333) duyurulmuş ama yayınlanmamış | Hepsi bir arada mimari, kısmi/tam örtme teorisi |
| **He et al. 2022** | Cam buğusu + damla birlikte | ✅ 1248/156/156 (indirildi) | Buğu sınıfı, maskesiz onarım, IPA bloğu, hazır kod |
| Watanabe & Nayar 1996 | Defocus'tan derinlik | ❌ Yok | Teorik temel (defocus çekirdeği) |
| Torralba et al. 2008 | 80M küçük görüntü | ⚠️ Geri çekildi | Doğal görüntü istatistiği gerekçesi |

## Kullanılabilir Veri Setleri (toplu)

| Veri seti | İçerik | Boyut | Erişim |
|---|---|---|---|
| Wang et al. Scratched Lens ✅ | Çizik/kirli koruyucu ↔ temiz, eşli (flare maskesi zip'te yok) | 970 eğitim / 281 test | https://github.com/wyf0912/flare-removal/releases/download/dataset/updated.zip |
| Qian et al. Raindrop (DeRaindrop) ✅ | Cama su püskürtülmüş ↔ temiz, eşli | 861 eğitim, test_a 58, test_b 249 | https://github.com/rui1996/DeRaindrop |
| He et al. MistAndRaindrop ✅ | Cam üzerinde buğu + damla ↔ temiz | 1248 / 156 / 156 bozuk görüntü | https://github.com/Da-He/mist_raindrop_removal |
| Li & Cao OROS ❌ | Kir, damla, çamur, partikül ↔ temiz | 2637 / 333 | Henüz yayınlanmamış |
| Hao et al. tarzı sentetik damla | Temiz görüntü + ışın izlemeli damla + **piksel maskesi** | İstediğimiz kadar | Kendimiz üreteceğiz (parametreler 5. bölümde) |
| Gu et al. tarzı sentetik kir | `I = I0·a + c·b` ile kir/leke eklenmiş görüntü | İstediğimiz kadar | Kendimiz üreteceğiz |

## Eksikler (makalelerde olmayan ama projede gereken)

1. **Cam/kir var mı yok mu sınıflandırması**: Hiçbir makale doğrudan "temiz mi kirli mi" sınıflandırıcısı önermiyor (derlemedeki rain-sensing yöntemleri araç sensörü/video odaklı). Wang et al. ve Qian veri setlerindeki kirli/damlalı ve temiz görüntüler **doğrudan çok sınıflı eğitim verisi** olarak kullanılabilir: `temiz / damla / kir-çizik`.
2. ~~Yağmur damlası verisi~~ → **Çözüldü:** Qian gerçek verisi + Hao yöntemiyle sentetik veri.

## Önerilen Proje Akışı (güncellendi)

```
Yüklenen fotoğraf
   │
   ▼
[1] Sınıflandırıcı (küçük CNN, 3 sınıf)     → temiz / yağmur damlası / kir-leke-çizik
   │                                          "temiz" ise olduğu gibi döndür
   ▼
[2] Maske çıkarıcı                           → damla/leke maskesi M  (+ morfolojik genişletme, Hao)
   │   eğitim etiketi: sentetik veride hazır maske,
   │   gerçek eşli veride |kirli − temiz| + eşik + morfoloji (Hao + Wang)
   ▼
[3] Onarım
    • Damla: Hao et al. 3RN (RGB + kenar girdisi, damla piksellerine 20× ağırlık)
    • Hafif kir/pus: Gu et al. modeli  I0 = (I − c·b)/a ,  c* = argmin ||∇I0||₁
    • Harmanlama: B = M·Î + (1 − M)·I   → iyileştirme ağı (SSIM + L1)
   ▼
[4] Web arayüzü: önce/sonra, tespit edilen maske gösterimi
```

**Değerlendirme:** PSNR + SSIM + **LPIPS** + görsel karşılaştırma (derlemedeki metrik eleştirisi nedeniyle).

**Eğitim verisi:** Wang (gerçek kir/çizik) + Qian (gerçek damla) + Hao yöntemiyle sentetik damla + Gu modeliyle sentetik kir.
