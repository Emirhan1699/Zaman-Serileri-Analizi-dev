# Zaman Serileri Analizi — Saatlik Sıcaklık Tahmini

Bu proje, UCI Air Quality veri setindeki saatlik sıcaklık (`T`, °C) ölçümlerini inceler ve sonraki 9 günün sıcaklığını tahmin eder. 12 Mart–10 Haziran 2004 arasındaki 2.160 gözlemin ilk 1.944’ü (81 gün) eğitim, son 216’sı (9 gün) test için kullanılır.

## Proje dosyaları

| Dosya | İçerik |
| --- | --- |
| [`23041010007_2.py`](23041010007_2.py) | Veri hazırlama, model eğitimi, tahmin ve grafik üretimi |
| [`AirQuality_23041010007_filtrelenmis.csv`](AirQuality_23041010007_filtrelenmis.csv) | Seçilen dönemin `Date`, `Time` ve `T` sütunları. Eksik sıcaklık ölçümleri boş bırakılmıştır. |
| [Analiz raporu (PDF)](23041010007_Rapor_2.pdf) · [Word sürümü](23041010007_Rapor_2.docx) | Yöntemler, grafikler ve sonuçların ayrıntılı değerlendirmesi |

## Kurulum ve çalıştırma

Depoyu yerel bilgisayarınıza alın ve proje klasörüne girin.

```bash
git clone https://github.com/Emirhan1699/Zaman-Serileri-Analizi-dev.git
cd Zaman-Serileri-Analizi-dev
```

**1. Ham veriyi hazırlayın.** UCI sayfasındaki **Download** düğmesiyle arşivi indirin. Arşivdeki `AirQualityUCI.csv` dosyasını `23041010007_2.py` ile aynı klasöre çıkarın. Betik, noktalı virgülle ayrılmış ve ondalık ayıracı virgül olan özgün CSV’yi okur. [UCI Machine Learning Repository — Air Quality](https://archive.ics.uci.edu/dataset/360/air%2Bquality)

**2. Python 3.12 ile bir sanal ortam oluşturun ve bağımlılıkları kurun.** Komutları proje klasöründe çalıştırın.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy "pandas<3" matplotlib scipy statsmodels arch "pmdarima>=2.1,<3"
```

Windows PowerShell’de aşağıdaki komutları kullanabilirsiniz.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy "pandas<3" matplotlib scipy statsmodels arch "pmdarima>=2.1,<3"
```

**3. Analizi çalıştırın.** Grafik pencereleri açıldığında sonraki aşamaya geçmek için pencereyi kapatın. Grafikleri yalnızca dosyaya kaydetmek için `MPLBACKEND` ortam değişkenini `Agg` olarak ayarlayın.

```bash
python 23041010007_2.py
```

Windows PowerShell’de betiği çalıştırmak için aşağıdaki komutu kullanın.

```powershell
.\.venv\Scripts\python.exe 23041010007_2.py
```

## Analizin akışı

1. Ham veride `-200` olarak işaretlenen sıcaklık ölçümleri eksik değer olarak alınır. Eğitim kümesindeki eksikler, 24 saatlik mevsimselliği kullanan STL yöntemiyle tamamlanır. Yöntem, eğitim verisinde ölçümleri geçici olarak gizleyerek doğrusal enterpolasyonla karşılaştırılır.
2. Eğitim serisine Box–Cox dönüşümü uygulanır. Durağanlık testleri (ADF, KPSS ve Phillips–Perron) ve ACF/PACF grafikleriyle 24 saatlik mevsimsel fark incelenir.
3. SARIMA adayları AIC, AICc ve BIC ile karşılaştırılır. Nihai model olarak `SARIMA(2,0,0)(0,1,1)[24] + drift` kullanılır ve model artıkları incelenir.
4. Son 216 saat için üretilen SARIMA tahminleri, Holt–Winters modelleri ve son 24 saati tekrarlayan mevsimsel naif yöntem ile karşılaştırılır. Test hataları RMSE (kök ortalama kare hata), MAE (ortalama mutlak hata) ve MAPE (ortalama mutlak yüzde hata) ile ölçülür.

## Çıktılar

- `AirQuality_23041010007_filtrelenmis.csv` her çalıştırmada yeniden yazılır. Eksik ölçümlerin olduğu hücreler boştur.
- `AirQuality_23041010007_tamamlanmis.csv` eğitim bölümündeki eksikleri STL ile tamamlanmış seriyi içerir.
- `Grafikler/` klasörüne zaman serisi, varyans incelemesi, ACF/PACF, artık tanıları ve tahmin karşılaştırmasını gösteren beş PNG kaydedilir.
- Terminalde özet istatistikler, model karşılaştırmaları, tahmin hataları ve %95 tahmin aralıklarının kapsama oranları gösterilir.

## Veri kaynağı

Vito, S. (2008). Air Quality [Veri seti]. UCI Machine Learning Repository. [DOI 10.24432/C59K5F](https://doi.org/10.24432/C59K5F)
