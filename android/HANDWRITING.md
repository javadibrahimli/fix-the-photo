# El yazısı yön testi · Android Lab 3.3.0

Kaynak [GNHK sayfa düzeyi veri kümesinin](https://huggingface.co/datasets/radhakrishnadeshpande/gnhk-pagelevel) İngilizce test bölümüdür. EXIF uygulandıktan sonra veri kümesindeki görüntü yönü 0° kabul edildi. İlk 32 sayfa geliştirmeye ayrıldı. Sonraki 140 sayfa dört ayrı açıdan değerlendirildi. Aynı sayfanın farklı açıları bağımsız belgeler değildir.

| Gereken düzeltme | Doğru çıkış | Kararsız | Yanlış dönüş uygulandı |
|---|---:|---:|---:|
| 0° | 140/140 | 5 | 0 |
| 90° | 136/140 | 4 | 0 |
| 180° | 135/140 | 5 | 0 |
| 270° | 136/140 | 4 | 0 |
| Toplam | 547/560 | 18 | 0 |

Kararsız durumda görüntü korunur. Bu nedenle düz sayfalardaki beş kararsız karar doğru çıktı sayılır. Toplam 542 açık doğru karar, 18 çekimser karar ve 13 düzeltilmemiş çıktı vardır. Dört açı birlikte ölçüldüğünde doğru yön oranı %97,68. Ters sayfaların %96,43’ü düzeltildi.

## Eski yöntemle karşılaştırma

Eski yön seçim kuralı, masaüstündeki phase4-work karakter ve yön puanlarıyla, sayfa bulundu varsayımıyla yeniden hesaplandı. 20 karakterden az olduğunda veya ilk güven %90’a ulaştığında belge modeli çağrılmıyordu. Önceki akışın OCR öncesindeki bu yaklaşımı düz sayfalarda 115/140, ters sayfalarda 107/140 doğru çıktı verdi. Yeni El yazısı yöntemi aynı 280 girdide 275 doğru çıktı verdi. Bu kıyas iki APK’nın telefon üzerinde uçtan uca ölçümü değildir.

Model çalışması bilgisayarda ONNX Runtime ile uygulamadaki doc.onnx dosyası kullanılarak yapıldı. Kotlin karar kodu ayrıca 344 düz ve ters model çıktısı üzerinden test edildi. Bu sayıya 32 geliştirme sayfasının iki görünümü dahildir. Testler kamera, sayfa tespiti, kırpma, Android görüntü çözücüsü ve OCR etkisini içermez. Türkçe el yazısı için ayrı bir sonuç yoktur.

## Tekrar çalıştırma

- [Yön ölçümü](tools/handwriting.py) için Python, NumPy, Pillow, PyArrow, OpenCV 4.12 ve ONNX Runtime kullanılır.
- Kotlin testleri için Android proje kökünde `./gradlew -PstandaloneLab :app:testReleaseUnitTest` çalıştırılır.
- Ham sonuçlarda -1 veya None kararsızlığı gösterir. Giriş fotoğrafları ve kişisel yazı içerikleri kaynak paketine dahil edilmemiştir.
