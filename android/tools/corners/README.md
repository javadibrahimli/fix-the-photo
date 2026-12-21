# Kâğıt kenarı ölçümü · Android 3.4.0

Aynı fotoğrafta dört köşenin ne kadar doğru bulunduğunu ölçmek için önerilen dörtgen ile bilinen sayfanın kesişim alanını birleşim alanına böldük (IoU). **IoU ≥ 0,90** başarılı sayılır. Bulunamayan sayfa sıfır puan alır. Katlanmış kâğıtta referans, açık sayfanın dörtgenidir. Bu ölçüm kırışıklıkların yüzeyden giderilmesini değerlendirmez.

| Durum | 3.3.0 | 3.4.0 |
|---|---:|---:|
| Belirgin sınır | 24/24 | 24/24 |
| Beyaz masa, açık kâğıt | 0/24 | 23/24 |
| Masadan biraz daha koyu kâğıt | 0/24 | 24/24 |
| Katlanmış köşe | 0/24 | 23/24 |
| Kırışıklıklar | 0/24 | 23/24 |
| Düşük ışık | 12/24 | 24/24 |
| Nesneler ve kısmi kapanma | 0/24 | 20/24 |
| Düşük ışık, kırışıklık, kat ve kapanma birlikte | 0/24 | 15/24 |
| **Toplam** | **36/192** | **176/192** |
| Ortalama IoU | 0,187 | 0,912 |
| Kâğıtsız sahnede yanlış tespit | 0/24 | 0/24 |

[Örnek bazında sonuçlar](results.csv) iki farklı tohumla oluşturulan 800 × 640 JPEG görüntülerinden gelir. İlk grupta (381) 85/96, ikinci grupta (9417) 91/96 sayfa bulundu. Yeni sürümün kaçırdığı 16 sayfada dörtgen döndürülmedi. Sentetik görüntüler özellikle zayıf kenarları zorlamak için seçildi. Bu oranlar günlük kullanımdaki başarı oranını tahmin etmez. Kâğıtsız kontroller küçük nesneler içerir. Büyük, dikdörtgen bir kapak gibi benzer nesneler yanıltıcı olabilir.

## Gerçek fotoğraf kontrolü

100 WildDoc fotoğrafında her iki sürüm de 97 dörtgen üretti. 94 sonuç aynı kaldı. Altı değişiklik ekran veya doku kurtarmasının devreye girdiği örneklerde görüldü. Otomatik eşlenmiş içerik bölgesi bulunan 73 fotoğrafta ortalama içerik kapsaması %94,98’den %95,41’e çıktı. Her iki sürümde 59 fotoğrafta kapsama en az %95 oldu. İçerik bölgesi gerçek kâğıt sınırından farklı olabilir. Bu ölçüm köşe doğruluğunu kanıtlamaz.

## Yeniden çalıştırma

Android klasöründe Gradle 8.13 dağıtımı hazır olmalı. JDK 21, NumPy, Python OpenCV ve masaüstünde org.openpnp:opencv:4.9.0-0 kullanılır. Android sürümü OpenCV 4.12 kullanır.

```sh
OPENCV_JAR=/path/to/opencv-4.9.0-0.jar bash tools/corners/check.sh
```

Betik geçici bir dosyada yeni dalı geri alan yamayı uygular. İki çalıştırma da aynı Kotlin PageDetector kodunu, All modunu, iki OpenCV iş parçacığını ve dört ısınma görüntüsünü kullanır. Yapay zekâ yedeği ve önizlemeler kapalıdır. Süre görüntü çözüldükten sonra başlar ve köşeler döndüğünde biter. Perspektif düzeltme, yön tayini ve arayüz süreye katılmaz.

## Köşe bulma süresi

Masaüstü JVM üzerinde ardışık tek geçiş, milisaniye. [Ham süreler](timings.csv) her grup için aynı sırada ölçüldü. P95, ölçümlerin yüzde 95’inin altında kaldığı süredir. WildDoc satır numarası benchmark/sample.txt sırasını izler. Betik sentetik grupları içerir. Gerçek fotoğraflar pakete eklenmemiştir.

| Grup | Önce medyan | Sonra medyan | Önce P95 | Sonra P95 |
|---|---:|---:|---:|---:|
| Sentetik, kontroller dahil (216) | 70,61 | 19,16 | 103,78 | 91,63 |
| Belirgin sınır (24) | 14,80 | 14,87 | 22,92 | 23,88 |
| Kâğıtsız kontrol (24) | 67,36 | 84,80 | 70,44 | 94,86 |
| WildDoc (100) | 48,88 | 46,97 | 234,67 | 262,73 |

Dört doğru doğrulanınca sonraki kurtarma işlemleri atlanır. Kanıt yetersiz olduğunda çizgi araması ek süre getirir. Gerçek fotoğraflarda medyan farkı küçük ve P95 daha yüksek. Cihaz performansı için aynı veriyle Android üzerinde tekrarlı ölçüm gerekir.

## Galeri

[Ana README’deki dört karşılaştırma](../../../README.md#paper-corner-detection) 381 grubundan seçildi. Görsellerdeki çizgiler dedektörün döndürdüğü koordinatları gösterir. Testin yazdırdığı geçici klasörü RESULTS değişkenine atayın. Matplotlib kuruluysa Android klasöründen çalıştırın.

```sh
MPLBACKEND=Agg python3 tools/corners/gallery.py "$RESULTS/381" ../docs/assets/corners
```
