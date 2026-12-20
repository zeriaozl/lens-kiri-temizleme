# Gu et al. (2009) — görüntüye göre yöntem seçici

Makale: *Removing Image Artifacts Due to Dirty Camera Lenses and Thin Occluders* (Gu, Ramamoorthi, Belhumeur, Nayar; SIGGRAPH Asia 2009).

## Dosyalar
| Dosya | İçerik |
|---|---|
| `gu2009/yontemler.py` | Makaledeki yöntemler: 4.2 kalibrasyon, 4.3 koleksiyon (polinom + RANSAC), 4.3.1 düzensiz aydınlatma, Denklem 7-8 c tahmini ve temizleme, 5.1 iki diyafram, 5.2 üç diyafram, Bölüm 6 inpainting ve bilateral filtre, kamera profili kaydet/yükle |
| `gu2009/analiz.py` | Girdi analizi: EXIF (f-sayısı), hizalılık (faz korelasyonu), periyodik engel skoru (FFT), düzensiz aydınlatma testi |
| `gu2009/secici.py` | **Karar ağacı** (`plan_sec`) ve çalıştırıcı (`calistir`) |
| `sec_ve_calistir.py` | Komut satırı aracı |
| `test_sentetik.py` | Her yolu sentetik veriyle doğrulayan testler |

## Karar ağacı
```
kalibrasyon desenleri var ─────────────────────────────► 4.2
≥2 görüntü, hizalı, f-sayıları farklı ─┬─ ≥3 görüntü ──► 5.2
                                       ├─ 2 + yarıçap ─► 5.1
                                       └─ 2, yarıçap yok ► eksik-bilgi
≥2 görüntü, hizasız, aynı boyut ───────────────────────► 4.3
1 görüntü ─┬─ kamera profili var ─┬─ profil temiz ─────► temiz
           │                      └─ profil kirli ─────► profil (Denklem 7-8)
           ├─ baskın periyodik engel izi ──────────────► desteklenmiyor (2. diyafram çekin)
           └─ diğer ───────────────────────────────────► eksik-bilgi (profil çıkarın)
Kir yollarında: aydınlatma düzensizse 4.3.1 (w = 0.3). Her yolda sonrası: Bölüm 6.
```

## Kullanım
```powershell
python sec_ve_calistir.py foto.jpg --sadece-plan
python sec_ve_calistir.py "kareler/*.jpg" --profil-kaydet kamera.npz
python sec_ve_calistir.py yeni_foto.jpg --profil kamera.npz
python sec_ve_calistir.py f56.jpg f28.jpg --fnum 5.6 2.8 --yaricap 3
python sec_ve_calistir.py a.jpg b.jpg c.jpg --fnum 11 8 5.6
python test_sentetik.py
```

## Test sonuçları (`test_sentetik.py`, 10/10)
| Test | Seçilen | PSNR (girdi → çıktı) |
|---|---|---|
| T1 tek görüntü, profil yok | eksik-bilgi | – |
| T2 kalibrasyonlu | 4.2 | 27.6 → 58.2 dB |
| T3 tek görüntü + kirli profil | profil | 26.5 → 58.7 dB |
| T3b tek görüntü + temiz profil | temiz | – |
| T4 80 karelik koleksiyon | 4.3 | 28.2 → 31.0 dB |
| T5 iki diyafram | 5.1 | 12.3 → 23.2 dB |
| T6 iki diyafram, yarıçap yok | eksik-bilgi | – |
| T7 üç diyafram | 5.2 | 12.3 → 23.3 dB |
| T8 tek görüntü + panjur | desteklenmiyor | – |
| T9 periyodik dedektör (ayrı küme) | 100 temiz fotoğrafta 0 yanlış alarm, engellilerde 84/90 yakalama | – |

## Sınırlar
- 4.2 ve profil testleri, kirin makalenin kendi modeliyle (Denklem 5) üretildiği ideal durumdur; gerçek fotoğrafta bu kadar yüksek PSNR beklenmez.
- **Tek ve kalibrasyonsuz bir fotoğrafta kiri körlemesine bulmak makalede yok.** Bu tür bir sezgisel yöntem denendi: temiz fotoğrafların %20-35'inde yanlış alarm verdi ve PSNR'ı düşürdü, bu yüzden çıkarıldı. Bu karar öğrenme tabanlı adıma bırakıldı.
- Yağmur damlası veri setleri (Qian, He) 4.3'ün varsayımını sağlamaz: damlalar her karede başka yerdedir, sabit lens kiri değildir. Bu setlere 4.3 uygulamak anlamsız bir profil üretir.
- 5.1 için yarıçap girilmesi gerekir. Piksel bazlı kabul kuralına rağmen toplam hata 20 iterasyondan sonra yeniden artabildiği için, toplam hatası en düşük β saklanır.

---

# Derin öğrenme modelleri ve demo uygulaması

## Klasörler
| Yol | İçerik |
|---|---|
| `derin/ortak.py` | Veri setlerinin eşleştirilmesi, veri yükleyici, zaman bütçeli eğitim döngüsü (kaldığı yerden devam eder), değerlendirme |
| `derin/hao.py` | Hao 2019: damla tespiti (RDN) → onarım (3RN, RGB + kenar) → iyileştirme (RFN); Qian2018 ile eğitilir |
| `derin/he.py` | He 2022: FFA-Net + IPA dikkat bloğu, MAE + 0.04·algısal kayıp; He2022 ile eğitilir |
| `derin/nafnet.py` | SIDL kıyaslamasındaki NAFNet; SIDL (tüm kir türleri) + Wang2023 ile eğitilir |
| `derin/lanet.py` | Dong ve ark. 2021 LANet: Laplace özelliklerinden yansıma güven haritası C, 3 adımlı tekrarlı ayrıştırma; yazarların ağırlıklarından Berkeley, Nature, TintedGlass-RDT, OpenRR-5k gerçek çiftleri ve Pascal VOC'tan sentetik yansımalarla ince ayar. Uygulamadaki yansıma yöntemi |
| `derin/licao.py` | Li ve Cao 2025 (denendi, LANet'in gerisinde kaldığı için uygulamadan çıkarıldı; `lanet.py` bazı yardımcılarını kullanır) |
| `derin/siniflandirici.py` | Kir türü sınıflandırıcısı (ResNet-18, çok etiketli: damla, buğu, çizik, leke, yansıma) |
| `egit.py` | Hepsini sırayla eğitir |
| `uygulama/` | Demo web uygulaması (`sunucu.py`, `yontemler.py`, `arayuz.html`) |

## Python ortamı
Kurulum için kök klasördeki README'ye bakın (`requirements.txt`). Windows'ta PyTorch, Microsoft Store Python'unun
uzun paket yolunda 260 karakter sınırına takılabilir; bu durumda sanal ortamı kısa bir yolda (ör. `C:\venv`) kurun.

## Eğitim
```powershell
python egit.py
```
- Süreler: hao 25+35+15 dk, he 120 dk, nafnet 150 dk, lanet 90 dk (`python egit.py lanet`; yazarların ağırlıkları `lanet_dong2021_hazir.pth` gerekir), sınıflandırıcı 20 dk (toplam ~7,5 saat + değerlendirme).
- Yarıda kesilirse aynı komut kaldığı yerden devam eder, bitmiş modeller atlanır.
- Ağırlıklar ve test sonuçları: `derin/agirliklar/` (`rapor.json`).
- `egit.py --deneme`: her model ~20 sn, ayrı klasöre; yalnızca kodun çalıştığını sınamak için.

## Demo uygulaması
```powershell
python uygulama\sunucu.py
```
Tarayıcıda http://127.0.0.1:8765 açılır. Akış: resim yükle → sınıflandırıcı kir türlerinin olasılığını verir →
uygunluğu %30'un üstündeki her yöntemin sonucu yan yana gösterilir → kullanıcı birini seçip indirir.
Kamera profili (.npz) ya da farklı diyaframlı ek çekimler verilirse Gu 2009 yolu da eklenir.

## Makaleden sapmalar
- He 2022: 6 grup × 19 blok yerine 3 × 10 (6 GB GPU ve süre için).
- NAFNet: orijinal NAFNet-32'den küçük (enc [1,1,2,4], orta 6); SIDL makalesindeki gibi her tür için ayrı değil, tek model.
- Hao 2019: sentetik Cityscapes verisi yerine Qian gerçek verisi, kaba maske |damlalı − temiz| > 30 ile (makalenin gerçek veri deneyindeki gibi).
- Dong 2021 LANet: makaledeki 60 dönemlik sıfırdan eğitim yerine yazarların ağırlıklarından 90 dk ince ayar; VGG-19 yerine VGG-16 algısal kayıp; çekişmeli kayıp yok. Çıktı biraz bulanık; daha keskin işleme denendi, gerçek fotoğraflarda yansımayı kaldırmadığı için geri alındı.
- Li ve Cao 2025 (çıkarıldı): makale tüm örtücüleri (kir, damla, yansıma) tek modelle kaldırır; bu projede yalnızca cam yansımalarını kaldırmak için kullanıldı. Makalenin OROS verisi ve kodu yayımlanmadığı için TintedGlass-RDT (renkli araç camı yansımaları) ile eğitildi; maske M yansımanın baskın olduğu bölgeyi, A yansıma katmanını temsil eder. Ağ küçük (1,7 M parametre, 3 ölçek), 90 dk. Test anında uyarlama (6 adım, yardımcı kayıpla) PSNR'ı 0,25–0,26 dB düşürdüğü için uygulamada varsayılan kapalı (`temizle(..., tta=True)` ile açılır). Test için veri setinin hazır test bölümlerinden yalnızca eğitimde hiç geçmeyen sahneler kullanıldı (1019'dan 12, 0917'den 11 sahne).
- Yansıma veri setleri (TintedGlass-RDT, Berkeley, Nature, OpenRR-5k, SIR²) ve yazarların LANet ağırlıkları depoya konmaz.
- Sınıflandırıcı makalelerde yok; projenin "kir var mı, hangisi?" adımı için eklendi.

## Denenip bırakılanlar
Eğitim gerektirmeyen iki yol ölçüldü ve uygulamaya alınmadı (her setten 25 test görüntüsü):
- Klasik damla tespiti + inpainting (Hamzeh derlemesi: Wu saliency + AdaBoost, Ishizuka Db): damlalı ve temiz görüntüde aynı oranda (~%4) damla buldu, PSNR iyileşmedi.
- Gu modelinin tek görüntü uyarlaması (koyu kanal ile a, b; Denklem 7 ile c): c üst sınıra kaçtı, PSNR 17-23 dB'den 9-11 dB'e düştü. Gu yöntemi kalibrasyon ya da çok kare ister.

## Eğitim sonuçları (16.12.2026, eğitimde görülmemiş test görüntüleri)

| Model | Test seti | PSNR girdi → çıktı | İyileşen görüntü |
|---|---|---|---|
| Hao 2019 | Qian test_a (58) | 23,81 → 27,05 dB | %97 |
| He 2022 | He test (60) | 17,19 → 20,42 dB | %100 |
| NAFNet (ince ayarlı) | SIDL val: toz / parmak / çizik / su / karışık (40'ar) | 18,49→21,81 · 20,15→22,46 · 22,28→25,37 · 21,77→23,37 · 16,49→19,34 | %62–95 |
| NAFNet (ince ayarlı) | Wang test (60) | 18,53 → 18,54 dB | %63 |
| Li ve Cao 2025 (yansıma) | TintedGlass real_pair_1019 (12 görülmemiş sahne) | 18,47 → 23,34 dB | %100 |
| Li ve Cao 2025 (yansıma) | TintedGlass real_pair_0917 (11 görülmemiş sahne) | 19,60 → 20,16 dB | %100 |
| Li ve Cao 2025 + test anında uyarlama | aynı setler | 23,09 · 19,90 | %100 · %82 |
| LANet (ince ayarlı) | TintedGlass 1019 / 0917 | 18,47 → 23,79 · 19,60 → 21,00 dB | |
| LANet (ince ayarlı) | OpenRR / Berkeley / Nature | 29,26 → 30,51 · 18,92 → 22,96 · 21,43 → 25,38 dB | |
| LANet (ince ayarlı) | SIR² Postcard / SolidObject / Wild | 20,94 → 24,01 · 23,62 → 24,36 · 24,62 → 25,34 dB | |

LANet 8 yansıma test setinin hepsinde girdiyi 0,7–5,3 dB iyileştirdi (TintedGlass'ta Li-Cao'dan 0,45 ve 0,84 dB daha iyi); uygulamada uygunluğu sınıflandırıcının yansıma olasılığına eşittir. Li-Cao satırları karşılaştırma için bırakıldı.
Li-Cao: 0917 setinde kazanç küçük kaldı (+0,56 dB); model her görüntüyü iyileştirdi ama yansımanın bir kısmı kaldı. İlk sürüm (tüm kirler için tek model) `licao_v1_tumkirler.pt` olarak saklandı.

Sınıflandırıcı AUC: damla 0,94 · buğu 1,00 · çizik 0,89 · leke 0,95 · yansıma 0,94; temiz/kirli doğruluğu %78 (yansıma etiketi eklenmeden önce %84).
Tüm sayılar `derin/agirliklar/rapor.json` içinde.

**Wang veri seti uyarısı:** yayınlanan arşivde `train_in` / `train_ref` klasörleri ters (970 çiftin %98'inde
train_in daha kontrastlı); test bölümü doğru. İlk eğitim bu hatayla yapıldı (NAFNet Wang testinde 18,5 → 15,5 dB
kötüleşti, sınıflandırıcı çizik AUC 0,41). `ortak.wang_ciftleri` düzeltildi; NAFNet 40 dk ince ayarla
(`python egit.py nafnet_ince`), sınıflandırıcı sıfırdan yeniden eğitildi. Eski sonuçlar `rapor_v1.json`.
Wang görüntüleri 160×120 piksel olduğundan bu setteki ölçümler sınırlı anlamlıdır.

**Bilinen sınır:** Hao yalnızca Qian (camda yağmur damlası) ile eğitildi; He verisi gibi sisli/farklı damlalarda
damla yerlerinde koyu lekeler bırakabiliyor. Uygulama buğu da algılandığında He'yi öne alır.
