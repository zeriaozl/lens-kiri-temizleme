# Lens ve Cam Kirlerinin Tespiti ve Giderilmesi

Dijital Görüntü İşleme dersi projesi. Kamera lensi veya önündeki cam üzerindeki kirleri (yağmur damlası, buğu, toz, parmak izi, çizik) tespit edip görüntüden temizleyen bir web uygulaması.

- **Ana yöntem:** Gu ve ark. (2009), *Removing Image Artifacts Due to Dirty Camera Lenses and Thin Occluders*. Bölüm 4.2, 4.3, 5.1, 5.2 ve 6 uygulandı.
- **Derin öğrenme modelleri:** Hao 2019 (yağmur damlası), He 2022 (buğu + damla), NAFNet (SIDL lens kirleri) ve kir türü sınıflandırıcısı (ResNet-18).
- **Uygulama:** yüklenen görüntüyü analiz eder, uygun yöntemleri çalıştırır, her birinin sonucunu önce/sonra karşılaştırmasıyla gösterir; kullanıcı birini seçip indirir.

## Klasörler

| Klasör / dosya | İçerik |
|---|---|
| `kod/gu2009/` | Gu 2009 yöntemleri ve girdiye göre yol seçici |
| `kod/derin/` | Hao, He, NAFNet ve sınıflandırıcı modelleri, eğitim kodu |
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
2. PyTorch'u GPU'nuza uygun sürümle kurun ([pytorch.org](https://pytorch.org/get-started/locally/)), sonra diğer paketleri:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Büyük model dosyalarını indirin.** `nafnet_ince.pt` (175 MB) ve `siniflandirici.pt` (128 MB) GitHub'ın 100 MB sınırını aştığı için depo sayfasının sağındaki **Releases** kısmında. İkisini de `kod/derin/agirliklar/` klasörüne koyun. Hao ve He ağırlıkları depoda zaten var.

## Çalıştırma

```powershell
cd kod
python uygulama\sunucu.py
```

Tarayıcıda http://127.0.0.1:8765 açılır. `test_gorselleri/` içindeki bir görüntüyü yükleyerek deneyebilirsiniz. GPU yoksa CPU'da da çalışır, yalnızca daha yavaştır.

Gu 2009 sentetik testleri: `python kod\test_sentetik.py`

## Sonuçlar (görülmemiş test görüntüleri, PSNR)

| Model | Test seti | Girdi → çıktı |
|---|---|---|
| Hao | Qian, yağmur damlası | 23,81 → 27,05 dB |
| He | He, sis + damla | 17,19 → 20,42 dB |
| NAFNet | SIDL toz / çizik / karışık | +3,32 / +3,09 / +2,85 dB |
| Gu 5.1 | Sentetik panjur engeli | 12,3 → 23,2 dB |

Sınıflandırıcı AUC: damla 0,92 · buğu 1,00 · çizik 0,90 · leke 0,94.

## Yeniden eğitmek isterseniz

Veri setlerini `veri_setleri/<klasör>/KAYNAK.txt` dosyalarındaki bağlantılardan indirip aynı klasörlere açın, sonra:

```powershell
cd kod
python egit.py
```

6 GB GPU'da toplam yaklaşık 7 saat sürer; yarıda kesilirse kaldığı yerden devam eder.
