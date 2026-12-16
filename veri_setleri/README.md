# Dijital Görüntü İşleme Projesi: Veri Setleri

Klasör adı = **İlkYazar + Yıl + İçerik**. Her klasörde makale, link ve lisans bilgisi için bir `KAYNAK.txt` dosyası var.

| Klasör | Makale (Masaüstündeki PDF) | İçerik | Boyut |
|---|---|---|---|
| `Wang2023_CizikLensKoruyucu/` | Wang et al., *Removing Image Artifacts From Scratched Lens Protectors* — `2302.05746v2.pdf` | Çizik/kirli lens koruyucu ↔ temiz | 970 eğitim + 281 test çifti |
| `Qian2018_YagmurDamlasi/` | Qian et al., *Attentive GAN for Raindrop Removal* (CVPR 2018). Bu veriye işaret eden PDF'ler: `jimaging-07-00052.pdf`, `2609.37870v1.pdf`, `2009.01466v2.pdf` | Cam üzerinde su damlası ↔ temiz | 861 eğitim + 58 test_a + 249 test_b |
| `He2022_SisVeYagmurDamlasi/` | He et al., *Adherent Mist and Raindrop Removal* — `2009.01466v2.pdf` | Cam üzerinde buğu + damla ↔ temiz | 1248 eğitim + 156 doğrulama + 156 test (bozuk görüntü) |
| `_indirilen/` | Orijinal zip dosyaları (yedek), makale adına göre alt klasörlerde | | ~2.5 GB |

## Klasör yapıları ve eşleşme kuralları

**Wang2023_CizikLensKoruyucu**
- `train_in/` (kirli) ↔ `train_ref/` (temiz), `test_in/` ↔ `test_ref/`
- Eşleşme: aynı dosya adı (`train_in/5.jpg` ↔ `train_ref/5.jpg`)
- Eğitim 1008×756, **test 160×120** (çok küçük). Flare maskeleri yok.

**Qian2018_YagmurDamlasi**
- `train/`, `test_a/`, `test_b/`. Her birinde `data/` (damlalı) ve `gt/` (temiz)
- Eşleşme: `data/12_rain.png` ↔ `gt/12_clean.png` (test_b'de .jpg). 720×480.

**He2022_SisVeYagmurDamlasi**
- `train/`, `val/`, `test/`. Tek klasörde temiz ve bozuk görüntüler bir arada.
- Dosya adı `XXX.Y-TYPE.png`: `XXX` = sahne no, `landscape` = temiz (GT), `spray` = bozuk görüntü.
- Bir temiz görüntüye birden çok bozuk görüntü karşılık gelir: `611.0-spray.png`, `611.1-spray.png` → `611.0-landscape.png`. 640×480.

## Bulunamayan / indirilmeyen veri setleri

| Makale | Veri seti | Durum |
|---|---|---|
| Li & Cao 2025, *Seeing through Unclear Glass* (`2509.01033v1.pdf`) | **OROS**: kir, damla, çamurlu su, partikül; 2637 eğitim + 333 test, 256×256 | Makalede "yayınlanacak" deniyor ama Aralık 2026 itibarıyla link bulunamadı |
| Hao et al. (`2609.37870v1.pdf`) | ~31.5K sentetik damla (Cityscapes) | Yayınlanmamış, makaledeki yöntemle kendimiz üreteceğiz |
| He et al. (`2009.01466v2.pdf`) ek deney | RESIDE (atmosferik pus, ~13K çift) | İndirilmedi: büyük boyutlu ve projenin ana konusu değil |
| Gu et al. (`dirtylens.pdf`), Watanabe (`Watanabe_CVPR96.pdf`) | — | Paylaşılan veri seti yok |
| Torralba et al. (`80millionImages.pdf`) | 80M Tiny Images | MIT 2020'de geri çekti |

## Kod
- `../kod/`: Gu et al. (2009) yöntemleri ve görüntüye göre yöntem seçici. Ayrıntılar `../kod/README.md` dosyasında.
- `../makale_analizi.md`: makalelerin yöntem ve veri seti analizi.

## Henüz olmayanlar
- `sentetik_damla/`: Hao et al. yöntemiyle üretilecek
- `sentetik_kir/`: Gu et al. modeliyle üretilecek
