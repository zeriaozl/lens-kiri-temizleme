# Lens ve Cam Kirlerinin Tespiti ve Giderilmesi

Dijital Görüntü İşleme dersi projesi. Kamera lensi veya önündeki cam üzerindeki kirleri (yağmur damlası, buğu, toz, parmak izi, çizik) ve cam yansımalarını tespit edip görüntüden temizleyen bir web uygulaması.

- **Ana yöntem:** Gu ve ark. (2009), *Removing Image Artifacts Due to Dirty Camera Lenses and Thin Occluders*. Bölüm 4.2, 4.3, 5.1, 5.2 ve 6 uygulandı.
- **Derin öğrenme modelleri:** Hao 2019 (yağmur damlası), He 2022 (buğu + damla), NAFNet (SIDL lens kirleri), Dong ve ark. 2021 LANet (yalnızca cam yansıması; yazarların ağırlıklarından beş yansıma veri setiyle ince ayarlandı) ve kir türü sınıflandırıcısı (ResNet-18, 5 etiket: damla, buğu, çizik, leke, yansıma).
- **Uygulama:** yüklenen görüntüyü analiz eder, uygun yöntemleri çalıştırır, her birinin sonucunu önce/sonra karşılaştırmasıyla gösterir; kullanıcı birini seçip indirir.

## Klasörler

| Klasör / dosya | İçerik |
|---|---|
| `kod/gu2009/` | Gu 2009 yöntemleri ve girdiye göre yol seçici |
| `kod/derin/` | Hao, He, NAFNet, LANet ve sınıflandırıcı modelleri, eğitim kodu |
| `kod/derin/agirliklar/` | Eğitilmiş ağırlıklar ve test sonuçları (`rapor.json`) |
| `kod/uygulama/` | Web uygulaması (`sunucu.py`, `arayuz.html`) |
| `kod/README.md` | Ayrıntılı teknik açıklama ve tüm sonuç tabloları |
| `test_gorselleri/` | Uygulamayı denemek için kirli örnek görüntüler |
| `veri_setleri/` | Yalnızca kaynak bilgileri (`KAYNAK.txt`); veriler boyutları nedeniyle depoda yok |
| `makale_analizi.md` | İncelenen makalelerin analizi |

## Kurulum

1. Python 3.11+ ile bir sanal ortam oluşturun:
   ```powershell
   python -m venv C:\venv
   C:\venv\Scripts\activate
   ```
2. PyTorch'u kurun, sonra diğer paketleri:
   ```powershell
   # NVIDIA ekran kartı varsa (CUDA 12.8):
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   # NVIDIA ekran kartı yoksa (yalnızca CPU, daha yavaş ama çalışır):
   pip install torch torchvision
   pip install -r requirements.txt
   ```
3. **Büyük model dosyalarını indirin.** GitHub'ın 100 MB sınırını aştıkları için depo sayfasının sağındaki **Releases** kısmındalar. Depo gizli olduğu için indirmeden önce tarayıcıda GitHub hesabınıza giriş yapmış olmanız gerekir. Üç dosyayı da `kod/derin/agirliklar/` klasörüne koyun:
   - **v1.1:** `siniflandirici.pt` (128 MB, 5 etiketli sınıflandırıcı) ve `lanet.pt` (125 MB, ince ayarlı LANet)
   - **v1.0:** `nafnet_ince.pt` (175 MB). Aynı sürümdeki eski `siniflandirici.pt` 4 etiketlidir, şimdiki kodla çalışmaz.

   Hao ve He ağırlıkları depoda zaten var. Yansıma veri setleri (TintedGlass-RDT, Berkeley, Nature, OpenRR-5k, SIR²) yalnızca araştırma amaçlı lisanslı olduğu için depoya konmaz; `veri_setleri/<klasör>/KAYNAK.txt` dosyalarındaki bağlantılardan indirilir. `lanet.pt` yalnızca bu ders projesi içinde kullanılmak içindir.

## Çalıştırma

```powershell
cd kod
python uygulama\sunucu.py
```

Tarayıcıda http://127.0.0.1:8765 açılır. `test_gorselleri/` içindeki bir görüntüyü yükleyerek deneyebilirsiniz. GPU yoksa CPU'da da çalışır, yalnızca daha yavaştır.

Gu 2009 sentetik testleri: `python kod\test_sentetik.py`. Bu test Qian2018 veri setini ister (`veri_setleri/Qian2018_YagmurDamlasi/KAYNAK.txt`); uygulamanın kendisi için veri seti gerekmez.

İnternet gerekmez. Sunucu açılırken konsolda `Model durumu:` satırı görünür; beş modelin hepsi `True` olmalı.

### Çalışmazsa

| Belirti | Çözüm |
|---|---|
| `Model durumu` satırında bir model `False` | O modelin dosyası `kod/derin/agirliklar/` içinde yok ya da adı farklı. Releases'tan inen dosya adı tam olarak `siniflandirici.pt`, `lanet.pt`, `nafnet_ince.pt` olmalı (tarayıcı `(1)` eklemişse silin). |
| `Error(s) in loading state_dict ... size mismatch` | v1.0'daki eski 4 etiketli `siniflandirici.pt` indirilmiş; v1.1'dekini indirin. |
| `ModuleNotFoundError: No module named ...` | Sanal ortam etkin değil ya da 2. adım atlanmış: `C:\venv\Scripts\activate`, sonra `pip install -r requirements.txt`. |
| `No module named 'derin'` | Komutu `kod` klasörünün içinden çalıştırın (`cd kod`). |
| `CUDA` ile ilgili hata | CPU sürümünü kurun: `pip uninstall torch torchvision`, sonra `pip install torch torchvision`. |
| Sayfa açılmıyor | Konsol penceresi açık kalmalı; adres http://127.0.0.1:8765. 8765 portu doluysa diğer programı kapatın. |
| `uygulama\baslat.ps1` Python bulamıyor | `$env:PYTHON_YOLU = "C:\venv\Scripts\python.exe"` yazıp betiği aynı pencerede çalıştırın ya da yukarıdaki komutu kullanın. |

## Sonuçlar (görülmemiş test görüntüleri, PSNR)

| Model | Test seti | Girdi → çıktı |
|---|---|---|
| Hao | Qian, yağmur damlası | 23,81 → 27,05 dB |
| He | He, sis + damla | 17,19 → 20,42 dB |
| NAFNet | SIDL toz / çizik / karışık | +3,32 / +3,09 / +2,85 dB |
| LANet (yansıma) | TintedGlass 1019 / 0917 | 18,47 → 23,79 · 19,60 → 21,00 dB |
| LANet (yansıma) | Berkeley / Nature / OpenRR / SIR² Wild | 18,92 → 22,96 · 21,43 → 25,38 · 29,26 → 30,51 · 24,62 → 25,34 dB |
| Gu 5.1 | Sentetik panjur engeli | 12,3 → 23,2 dB |

Sınıflandırıcı AUC: damla 0,94 · buğu 1,00 · çizik 0,89 · leke 0,95 · yansıma 0,94; temiz/kirli doğruluğu %78.

## Yeniden eğitmek isterseniz

Veri setlerini `veri_setleri/<klasör>/KAYNAK.txt` dosyalarındaki bağlantılardan indirip aynı klasörlere açın, sonra:

```powershell
cd kod
python egit.py
```

6 GB GPU'da toplam yaklaşık 7 saat sürer; yarıda kesilirse kaldığı yerden devam eder.
