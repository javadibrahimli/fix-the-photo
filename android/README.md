# Fix the Photo Lab 3.4.2 · Android

Belgeyi kameradan çekin veya galeriden seçin. İşlem sırasında aşamaları izleyin. Sonuçta giriş ve işlenmiş fotoğrafı karşılaştırın. Aynı soruyu iki görüntü için gönderdiğinizde yanıtlar ayrı ayrı akarak yerel geçmişe kaydedilir.

Yeni kurulum İngilizce açılır. Türkçe için **Settings → Appearance and language → Türkçe** yolunu izleyin. Ana ekrandaki etkin mod kartı ayarları açar.

[Ekran görüntüleri ve kurulum](../README.md#arayüz-turu) · [APK dosyaları](https://github.com/javadibrahimli/fix-the-photo/releases/tag/android-v3.4.2)

## 3.4.2 · Logo ve dağıtım

Başlatıcı ve sistem açılış ekranı uyarlanabilir simgeyi kullanır. Android 13 ve üzerindeki temalı simgeler için tek renkli katman bulunur. Ana ekrandaki mod kartı aynı logoyu taşır.

`./gradlew -PstandaloneLab -PsplitApks :app:assembleRelease` dört bağımsız APK üretir. Telefonun desteklediği tek bir APK kurun. Çoğu güncel telefon için arm64-v8a uygundur. İşlemciyi doğrulamak için `adb shell getprop ro.product.cpu.abilist` çıktısındaki ilk desteklenen mimariyi seçin. Her pakette aynı modeller ve örnekler bulunur. Tek evrensel APK için `-PsplitApks` seçeneğini kaldırın.

[main 594fe15](https://github.com/javadibrahimli/fix-the-photo/tree/594fe15f5f593cd0b08931e6ffc8f67431e51cd6) ile karşılaştırıldı. Sınıflandırıcılar değişmedi. Noktalama işaretleri Android'de zaten tek tek değerlendirilir. Aynı geometriyle yapılan karşılaştırmada birleşik yön yöntemi %70,35, isteğe bağlı `single_photo` %70,15 doğruluk verdi. Mobil uygulamanın yöntemleri korunmuştur. Bunlar masaüstü değerlendirmesinin sonuçlarıdır.

## 3.4.1 · Bellek kullanımı ve bakım

Kâğıt kenarındaki gri düzeylerin medyanı 256 kutulu histogramdan hesaplanır. Açı taraması tek piksel tamponunu kullanır. Ders modunda küçültülmüş önizleme üzerine doğrudan çizilir, kaynakla aynı boyuttaki görüntüler önce kopyalanır. Algoritma seçimi ve eşikler korunur.

Masaüstünde 3.4.0 ile yapılan karşılaştırmada 216 sentetik görüntü ve 100 gerçek fotoğraf için köşe koordinatları ve kararlar eşleşti. 20 gerçek fotoğraftaki yön analizi görüntüleri de piksel düzeyinde aynı kaldı. Bu kontroller telefon üzerindeki çalışma süresini ölçmez.

## 3.4.0 · Düşük kontrastlı kâğıt kenarları

İlk tarama sayfa bulamazsa **Kenar doğrulama** aşaması yerel parlaklık ortalamasını çıkarır. Kopuk çizgileri birleştirir ve karşılıklı kenar çiftlerinden dört köşe hesaplar. Kat izlerini elemek için her kenar boyunca 32 noktada, iki yönde 3, 7 ve 13 piksel uzaklıktaki parlaklık farklarını denetler. Kadraj dışına taşan ölçümler destek sayılmaz. Birbirine yakın puan alan farklı dörtgenler varsa bu adım karar vermez.

İşlem en fazla 560 piksel uzun kenar ve 20 aday çizgiyle sınırlıdır. Hızlı, Ders ve Temel matematik modlarında çalışır. Ek model veya ağ bağlantısı gerektirmez. Kâğıt ile yüzeyin ayırt edilemediği durumlarda sonuç ekranından köşeleri elle ayarlayın.

[Önce ve sonra karşılaştırması, örnekler ve ölçüm yöntemi](tools/corners/README.md)

## 3.3.0 · El yazısı

**Ayarlar → Ön işleme → Yön yöntemi → El yazısı** seçeneğini Hızlı veya Ders moduyla kullanın. İngilizce menüde **Settings → Preprocessing → Orientation method → Handwriting**. Temel matematik modunda cihazdaki sinir ağı çalışmaz. Önceden kaydedilmiş görüntüleri yeniden işlemek gerekir.

- Tam sayfa ve merkezden alınan dört yönlü tahminler aynı koordinat sistemine taşınır. İki görünüm de aynı sınıfa en az 0,70 puan verirse erken karar çıkar.
- Belirsiz durumda dokuz karenin düz ve 180° çevrilmiş halleri birlikte değerlendirilir. Kanıt yetersizse El yazısı modu sayfayı olduğu gibi bırakır. Elle seçilen açı önceliklidir.
- Birleşik ipuçları modunda yerel yedek açıkken basılı metin tahmini çok güvenli olsa bile belge denetimi çalışır. Bu ek kontrol süreyi artırabilir.
- [GNHK test dosyası](https://huggingface.co/datasets/radhakrishnadeshpande/gnhk-pagelevel) için EXIF yönü uygulanır, uzun kenar en fazla 1500 piksele küçültülür. İlk 32 sayfa geliştirme, kalan 140 sayfa değerlendirme grubudur. Test sayfa sınırı tespiti ve OCR öncesinde yalnızca okuma yönünü ölçer. Görseller uygulamaya dahil edilmez.
- Tekrar ölçüm için `python3 tools/handwriting.py test-00000-of-00001.parquet` çalıştırın. Sonuçta -1 kararsızlığı gösterir. Kotlin testleri uygulamanın karar kodunu kaydedilmiş model puanlarıyla yeniden çalıştırır.

## 3.2.0 değişiklikleri

- Hızlı ve Ders modları aynı yöntem seçimlerini kullanır. Bağımsız yön ve grafik değerlendirmeleri paralel çalışır. Metin bileşenleri tekrar kullanılır. Kağıt maskeleri OpenCV eşikleme ve bit işlemleriyle oluşturulur.
- Sonuçlarda her aşamanın kararı ve süresi gösterilir. Hızlı ve Temel matematik modlarında çubuklar en uzun adıma göre ölçeklenir. Ders modunda önizleme üretimi ölçüme dahildir. Atlanan işlemlerde görülen süre karar ve kayıt hazırlığına aittir.
- Ders ekranında **Mathematical model → Expand equation** ile tam boy formül açılır. Uzun formülleri yatay kaydırabilirsiniz.
- Masaüstündeki hızlanma oranları telefona uygulanamaz. Cihaz bazında ölçüm için aynı boyut ve yöntem ayarlarını kullanın.

## Süre ölçümü

**Ayarlar → İşlem modu** seçimi saklanır. Varsayılan Ders modu aşama anlatımını korur.

- **Hızlı** seçili sayfa, geometri, yön ve yerel yedek ayarlarını kullanır.
- **Temel matematik** klasik kontur, doğru kesişimi ve sınır kontrolü, köşe iyileştirme, seçili geometrik düzeltme ve kural tabanlı yön hesabını kullanır. Ekran, doku, kesik sayfa kurtarma, öğrenilmiş sınıflandırıcılar, ONNX ve OCR devre dışıdır.

İki ölçüm modunda adım sunumu, beklemeler ve ara JPEG dosyaları atlanır. Monoton saat OpenCV hazırlığından hemen önce başlar ve sonuç JPEG’i yazıldığında durur. Girişin arşivlenmesi, veritabanı kaydı ve ekran çizimi hariçtir. Mod ve süre sonuçta ve geçmişte görünür. İlk çalıştırma kütüphane veya model yükleme maliyetini içerebilir. Karşılaştırma için aynı fotoğrafı aynı boyut, kalite ve geometri ayarlarıyla her modda bir kez ısıtıp ardından birkaç kez ölçün.

## Etkileşimli laboratuvar

GitHub sürümünde **Örnekleri incele** bölümü eğik belge, zayıf kontrast, ters sayfa ve karanlık ekran örneklerini sunar. Bunlar projenin kendi ürettiği grafiklerdir.

Yalnızca yerel araştırma derlemesinde **WildDoc örnekleri** dört gerçek belge fotoğrafını çevrimdışı sunar. Kaynak `WildDoc_images_400` klasörüdür. JPEG dosyaları yeniden kodlanmadan pakete alınır. Dosya adları kartlarda görünür. Veri kümesinin kendi kullanım koşulları geçerlidir.

| WildDoc fotoğrafı | İncelenecek durum | Beklenen saat yönü dönüşü |
| --- | --- | --- |
| TableVQA-vwtq-1-1416.jpg | Yan çekilmiş, kenarları düzensiz tablo | 270° |
| ChartQA-test_augmented-4-2261.jpg | Uzak çekim, yan grafik | 90° |
| ChartQA-test_augmented-1-1424.jpg | Ters duran grafik | 180° |
| TableVQA-fintabnetqa-2-122.jpg | Ters çekilmiş finans tablosu | 180° |

Örnekler kamera ve galeride kullanılan mod ve ayarlarla çalışır. Açılar beklenen dönüşü gösterir. Uygulama yönü fotoğrafın içeriğinden belirler. Sonuç ve süreler telefonda hesaplanır. Fotoğraflar analiz için ağ bağlantısı gerektirmez. Yalnızca model soruları seçilen sağlayıcıya gider.

Sonuçta **Nasıl çalışır?** düğmesine basın. Numaralı şeritten bir aşama seçin veya aşağı kaydırın. **Bu adım** o işlemin gerçek girdisini ve önizlemesini gösterir. **Kümülatif** başlangıç fotoğrafıyla o noktadaki renkli sonucu karşılaştırır. Çizgileri görmek için analiz katmanını açın. Aynı fotoğraf korunmuşsa ekranda tek görsel bulunur. Şemalar çalışma ilkesini örnekler. Ölçüm alanları gerçek işlemden gelir. Perspektif kartında 0° değeri homografinin hedef dikdörtgenine aittir, bağımsız bir doğruluk testi değildir.

Köşe kartındaki **Analiz görüntüleri** bölümünde gri analiz, Gauss, Canny, kapama, uzaklık ve parlaklık/doygunluk ara görüntüleri incelenebilir. Doku araması gerektiğinde Laws enerjisi de kaydedilir. Görüntü ile çizim ayrıdır. **Hareketi azalt** anlatıdaki animasyonları durdurur. Karttaki şemaya dokunmak animasyonu yeniden başlatır.

## Ön işleme

Referans [main 2326c90](https://github.com/javadibrahimli/fix-the-photo/tree/2326c90e6f6b03e30fbe8923bdf2c2ef25388f66) ve varsayılan hat `rectify_ai+orient_ensemble`. Android uyarlaması Kotlin ve OpenCV ile çalışır. Masaüstü koduyla bit düzeyinde eşitlik hedeflenmez. Örneğin 1500 üzerindeki karakterler Kotlin rastgele seçicisi ile örneklenir. Renkli sonuca etkisi olmayan GraphCut siluet düzeltmesi ve deneysel fotometrik filtreler çalıştırılmaz. Ayarlarda klasik, ekran, doku, kadraj ve kenar eleme deneylerini ayrı seçebilirsiniz. Geometri için perspektif, kırpma ve A4 seçenekleri bulunur. Yön hesabı birleşik, kural tabanlı veya OCR öncelikli olabilir. Yeni kurulumlarda çevrimdışı yedek açık gelir. Mevcut tercihler korunur.

| Ekrandaki aşama | Yöntem |
| --- | --- |
| Görseli hazırlama | Kamera yönünü okuyarak renkli görüntüyü sRGB çalışma boyutuna getirir ve giriş JPEG’ini hazırlar. |
| Sayfa köşeleri | Üç eşikte Canny, kontur ve dışbükey gövde adayları, geometrik kontroller, kenar kontrastı ve ağırlıklı sıralama. |
| Kenar doğrulama | Kadraja temas eden adaylarda kesilen metni arar. İzole karşı kadraj temaslarında kenarların dört bölümündeki destek ve iç yüzey ölçümüyle veto uygular. |
| Ekran tespiti | Hareketli parlaklık eşikleri, koyu sınırlar, Huber doğru uyumu ve kadraja açık kenarları denetler. |
| Yüzey dokusu | Beş Laws filtresiyle doku enerjisini çıkarır. İki parlaklık ve dört enerji eşiğiyle sayfa aramasını yineler. |
| Kadrajdan taşan kâğıt | Siluet ve fiziksel kenarların kesişiminde Hough çizgilerini kullanır. Kadrajla tamamlama ve karşı kenarı sınırlama adaylarını görünür siluetle karşılaştırır. |
| DocAligner yedeği | Yerel FastViT ONNX modeli dört köşe ısı haritası üretir. Geçerli klasik köşenin ardından atlanır. Yalnızca etkinse ve geometrik yöntemler sayfa bulamadıysa çalışır. |
| Köşeleri hassaslaştırma | Klasik Canny adaylarında Welsch çizgi uyumu ve kesişim, hizalama ölçümü iyileşirse kullanılır. Taşma denetimi Lab renkleri ve yazı yoğunluğunu kullanır. |
| Perspektif | Varsayılan seçenekte dört noktalı homografi ve bikübik örnekleme. Alternatifler sınır kutusu kırpımı ve uygun oranlarda A4 boyutlamasıdır. |
| Yön analizine hazırlık | Sayfa bulunmadığında yön hesabı için geçici bir analiz görünümü üretir. Kâğıt bölgesi veya metin bloğu, izdüşümle ince eğim ve koyu zemin kontrolü kullanılır. Yalnızca yön kanıtına girdi olur. |
| Yazı çizgileri ve noktalama | İki eksende metin bileşenleri, karakter taban çizgileri ve noktalama oyu. |
| Yerleşim ve grafik ipuçları | Yakın komşu hiza desteği, yatay/dikey izdüşüm enerjisi ve grafik çubuklarının taban çizgileri. |
| Karakter şekli oylaması | HOG, 8×8 karakter yaması ve kaynak depodaki lojistik sınıflandırıcı ile dört yönde puanlama. |
| Yön kararı | Birleşik ipuçlarında 10 karakter ve %50 güven aranır. Yerel yedek açıksa PP-LCNet, karakter sayısı veya ilk tahminin güveni ne olursa olsun önce merkez ve sayfayı, gerekirse dokuz bölgeyi kontrol eder. El yazısı modunda yalnızca belge modeli kullanılır. |
| Tesseract ile yön tespiti | Etkin olduğunda yazı sistemi ve yön tespiti, ardından dört turda OCR okunabilirliği. |
| Okuma yönü | Kabul edilen açıyla renkli görüntüyü 0°, 90°, 180° veya 270° yönüne getirir. |

Köşe, metin ve yerleşim önizlemeleri renkli fotoğraf üzerinde işaretlenir. Sonuç listesindeki her aşamanın ayrıntısında önce ve sonra görüntüleri, tekrar oynatılabilir geçiş ve süre bulunur. Süreler monoton saatle ölçülür. Toplam, hazırlık ve ara çıktı yazımı dahil aşama sürelerinin toplamıdır. Animasyonlar ve ağ istekleri bu ölçümün dışında kalır. Eski veritabanı kayıtlarında süre alanı **Ölçülmedi** görünür.

Sonuç ekranında köşeleri ve dönüşü elle ayarlayabilirsiniz. Yön hesabında kullanılan dâhili eşik ve maske ölçümleri renkli sonuca ayrı bir filtre olarak uygulanmaz. Deneysel `scan` ve `scan_ocr` fotometrik hattı mobil üretim akışının dışındadır.

## Model bağlantısı ve sohbet geçmişi

**Ayarlar → Model bağlantısı** bölümünde sağlayıcı ve görsel model seçin. İlk kurulumda Gemini 3.5 Flash-Lite seçilidir. **API anahtarı al** bağlantısından sağlayıcının kendi anahtarını oluşturun. **Görsel bağlantısını test et** küçük bir mavi kareyle API’yi sınar. **Bağlantıyı kaydet** seçimi etkinleştirir.

| Sağlayıcı | Hazır görsel modeller | Temel uç nokta |
| --- | --- | --- |
| Gemini | `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` | `https://generativelanguage.googleapis.com/v1beta` |
| OpenRouter | `google/gemma-4-26b-a4b-it:free`, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | `https://openrouter.ai/api/v1` |
| Groq | `qwen/qwen3.8-27b` | `https://api.groq.com/openai/v1` |
| Mistral | `ministral-8b-2512` | `https://api.mistral.ai/v1` |
| Özel API | Model kimliğini siz girersiniz | OpenAI uyumlu HTTPS Chat Completions |

Ücretsiz erişim sağlayıcı planına, modelin kullanım durumuna ve kotasına bağlıdır. Mistral API erişimi olan bir plan gerektirir. Bir karşılaştırma iki model isteği oluşturur. Anahtarlar Android Keystore ile şifrelenir ve sağlayıcı uç noktasına bağlı saklanır. [Gemini fiyatlandırması](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) · [OpenRouter ücretsiz modelleri](https://openrouter.ai/collections/free-models/) · [Groq kotaları](https://console.groq.com/docs/rate-limits) · [Mistral API planları](https://docs.mistral.ai/admin/billing-usage/usage-limits/)

Geçmişten bir taramayı açıp **Model yanıtlarını karşılaştır** ekranına gidin. Sorunun üç nokta menüsündeki **Soruyu sil**, o soruyu ve bağlı yanıtları kaldırır. **Düzenle ve yeniden sor**, düzenlenebilir bir taslak açar. Gönderdiğinizde yeni bir karşılaştırma oluşturulur. Bir kesinti yaşandıysa ilgili yanıtı aynı modelle yeniden deneyebilirsiniz.

## Derleme ve çalıştırma

JDK 17 veya 21, Android SDK Platform 36, Build Tools 35.0.0, NDK 27.0.12077973 ve CMake 3.22.1 kullanın. Android Studio’da `android/` dizinini açın veya terminalde `ANDROID_HOME` değişkenini tanımlayın. Gradle Wrapper, ilk derlemede Google Maven, Maven Central ve Tesseract4Android için JitPack’e erişir. Uygulama Android 10 ve üstünü destekler.

Varsayılan galeri hazır gelir. Tam tarama hattı için [DocAligner FastViT SA24 256](https://drive.usercontent.google.com/download?id=14vUH77v6yGg7zFctUgcT6BzV5Iisg4Dl&export=download&confirm=t) modelini indirip `fastvit-sa24-256.onnx` olarak bir klasöre kaydedin. Python 3.9+ ile aşağıdaki yardımcı aracı çalıştırın. Araç [SHA-256 listesini](tools/assets.json) kontrol eder ve modeli yerel varlıklara kopyalar. İmzalı APK’lar modeli içerir.

```sh
cd android
python3 tools/prepare_assets.py /path/to/models
./gradlew -PstandaloneLab -PsplitApks :app:testReleaseUnitTest :app:assembleRelease
./gradlew :app:assembleDebug :app:installDebug
```

**Yerel araştırma ve cihaz testleri** için erişim izniniz olan orijinal WildDoc görselleri ve DocAligner referans JPEG’i gerekir. `--wilddoc` yalnızca araştırma galerisini hazırlar. `--instrumentation` ayrıca cihaz testi dosyasını doğrular. Aşağıdaki örnekte mevcut Lab kaynak dizinini kullanabilir veya araçla birden fazla dizin verebilirsiniz. Araştırma görselleri Git dışında kalır. Dağıtım derlemesinde `-PwildDocGallery` kullanmayın.

```sh
python3 tools/prepare_assets.py --instrumentation /path/to/local/Lab/app/src
./gradlew -PwildDocGallery :app:connectedDebugAndroidTest
```

Windows’ta `gradlew.bat` kullanın. Debug APK `app/build/outputs/apk/debug/app-debug.apk` altında oluşur. `./gradlew :app:assembleRelease` R8 ile küçültülmüş imzasız APK’yı oluşturur. Dağıtım imzası için Android Studio’daki **Generate Signed Bundle / APK** üzerinden kendi anahtarınızı kullanın.

## Kaynak düzeni

| Konum | İçerik |
| --- | --- |
| [domain](app/src/main/java/com/fixthephoto/mobile/domain) | Tarama, zamanlama ve karşılaştırma modelleri |
| [data/scan](app/src/main/java/com/fixthephoto/mobile/data/scan) | OpenCV geometri, süre ölçümü, yerel ONNX ve OCR |
| [data/local](app/src/main/java/com/fixthephoto/mobile/data/local) | Room, geçmiş kaydı, Keystore ve dışa aktarma |
| [data/remote](app/src/main/java/com/fixthephoto/mobile/data/remote) | Model uç noktaları, görsel istek ve SSE |
| [ui](app/src/main/java/com/fixthephoto/mobile/ui) | MVVM, Compose, tema, kamera ve aşama animasyonları |
| [app/build.gradle.kts](app/build.gradle.kts) | Gradle ve yerel araç zinciri bağımlılıkları |

Daldaki sınıflandırıcı ağırlıkları Android için little-endian FP64 olarak paketlenmiştir. DocAligner FastViT SA24 256, referans dalın `page_ai.py` dosyasındaki modeldir. SHA-256 özeti `7f9f5a8935b2eb22b3ee0245d34996063f54562df390d34714af2d76928695bc`. Apache 2.0 lisansları uygulama varlıklarına eklenmiştir. [DocAligner lisansı](app/src/main/assets/docaligner/LICENSE) · [Tesseract lisansı](app/src/main/assets/tessdata/LICENSE) · [ONNX Runtime Android](https://onnxruntime.ai/docs/get-started/with-mobile.html)

## Ders içeriği ve geliştirme

- [StoryScreen.kt](app/src/main/java/com/fixthephoto/mobile/ui/StoryScreen.kt) tek bir StepExplainer ile her kartı oluşturur. [LessonDiagram.kt](app/src/main/java/com/fixthephoto/mobile/ui/LessonDiagram.kt) Compose Canvas üzerinde görünür şemayı çizer.
- [steps.json](app/src/main/assets/education/steps.json) Stage adına göre formül, değişkenler, açıklama, ölçüm ve şema tanımlarını taşır. Başlıklar ve kısa amaçlar Android TR/EN kaynaklarındadır. [analysis.json](app/src/main/assets/education/analysis.json) ara görüntülerin notlarını içerir.
- Formüller çevrimdışı MathText ile önceden işlenmiştir. Katalog değişirse Python, Matplotlib ve Pillow yüklü ortamda `python3 tools/formulas.py` çalıştırın. Uygulama bu araçları gerektirmez.
- [samples.py](tools/samples.py) test belgelerini üretir. GitHub sürümü aynı dört örneğin [galeri kopyalarını](app/src/demo/res/drawable-nodpi) kullanır. ScanStoreTest, paketlenen WildDoc dosyalarının SHA-256 değerini, 16 aşamayı, düzeltme açısını ve köşelerin ana daldaki referans sonuçlarına yakınlığını denetler. Referans köşeler algoritmanın çıktısıdır ve elle işaretlenmiş kesin sınırlar olarak yorumlanmamalıdır.
- Room mevcut tarama, karar, zaman ve görüntü kayıtlarını tutar. Yeni ölçümler her taramanın özel dizinindeki lab.json dosyasındadır. lab-*.jpg önizlemeleri aynı dizinde saklanır ve tarama silindiğinde birlikte kaldırılır.
- PP-LCNet [PaddlePaddle modeli](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/tree/7330ab7039123e46af2dc03154b9969aa412c61d) SHA-256 `af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92`. [Lisans](app/src/main/assets/orientation/LICENSE). Model çıktısı güven eşiğini geçmezse gerekirse Tesseract kullanılır.
- Teslim edilen Lab sürümü `./gradlew -PstandaloneLab -PsplitApks :app:assembleRelease` ile üretilip ayrı yerel anahtarla imzalanır. Paket kimliği `com.fixthephoto.mobile.lab`. Önceki sürümle yan yana kurulabilir ve kendi verilerini saklar. Özgün paket kimliğini korumak için parametreyi kaldırın. Eski uygulamayı yerinde güncellemek için ilk imza anahtarı gereklidir. İmza dosyalarını kaynak paketine eklemeyin.

## Kaynak ve modeller

Bu Android uyarlaması [fix-the-photo](https://github.com/javadibrahimli/fix-the-photo) yöntemlerinden türetilmiştir. Kaynak projenin [GPLv3 lisansı](LICENSE) pakette yer alır. Model dosyaları ilgili dağıtıcıların lisanslarını taşır. Ana daldaki karakter ve füzyon ağırlıklarını yeniden üretmek için NumPy ile `python3 tools/export_weights.py /yol/fix-the-photo` çalıştırın. Kaynak olarak yukarıda belirtilen commit kullanılmalıdır. DocAligner dışındaki gerekli ağırlıklar, örnekler ve formüller kaynak paketinde hazırdır.
