<p align="center"><img src="android/docs/branding/app_icon.png" width="96" alt="Fix the Photo simgesi"></p>

# Fix the Photo Lab · Android 3.4.2

Telefonla çekilmiş bir tabloyu veya grafiği düzeltin, aynı soruyu özgün ve düzeltilmiş fotoğraf için sorup yanıtları karşılaştırın. Uygulama sayfa sınırlarını, perspektifi ve okuma yönünü cihazda hesaplar. Fotoğraf düzeltmek için hesap veya API anahtarı gerekmez.

**[Android sürümünü indir](https://github.com/javadibrahimli/fix-the-photo/releases/tag/android-v3.4.2)** · [Teknik kılavuz](android/README.md) · [Kaynak kod](android/app/src) · [İmza ve dosya doğrulama](android/docs/SHA256SUMS)

## Telefona kurulum

Android 10 ve üzeri desteklenir. Aşağıdan cihazınızla uyumlu **tek APK** seçin. İndirilen dosyayı açıp Android’in kurulum adımlarını izleyin. İlk açılışta **Settings → Appearance and language → Türkçe** yolunu izleyebilirsiniz.

| Cihaz | APK |
| --- | --- |
| Güncel 64 bit ARM telefon ve tabletler | [arm64-v8a](https://github.com/javadibrahimli/fix-the-photo/releases/download/android-v3.4.2/FixThePhoto-Lab-3.4.2-arm64-v8a.apk) |
| 32 bit ARM cihazlar | [armeabi-v7a](https://github.com/javadibrahimli/fix-the-photo/releases/download/android-v3.4.2/FixThePhoto-Lab-3.4.2-armeabi-v7a.apk) |
| 64 bit Intel/AMD emülatörler | [x86_64](https://github.com/javadibrahimli/fix-the-photo/releases/download/android-v3.4.2/FixThePhoto-Lab-3.4.2-x86_64.apk) |
| 32 bit Intel cihazlar | [x86](https://github.com/javadibrahimli/fix-the-photo/releases/download/android-v3.4.2/FixThePhoto-Lab-3.4.2-x86.apk) |

ADB ile mimariyi öğrenmek için `adb shell getprop ro.product.cpu.abilist` çalıştırın ve listedeki ilk desteklenen mimariyi seçin. Dört APK ve SHA256SUMS aynı klasördeyse `shasum -a 256 -c SHA256SUMS` ile tamamını denetleyebilirsiniz. Tek dosya için `shasum -a 256 dosya.apk` çıktısını listedeki satırla karşılaştırın.

- Paket kimliği `com.fixthephoto.mobile.lab` · sürüm kodu `12` · hedef API `36`
- İmza sertifikasının SHA-256 özeti `64975bf7fbed1e17bb8f931f6897c2a4afc320bd63279cbacce4f267670589ba`

## Arayüz turu

| Tara ve örnek seç | Sonucu karşılaştır | Sayfa köşelerini incele |
| --- | --- | --- |
| ![Kamera, galeri ve dört belge örneği](android/docs/screens/galeri.png) | ![İşlenmiş grafik ve dışa aktarma seçenekleri](android/docs/screens/sonuc.png) | ![Köşe tespiti ve analiz katmanı](android/docs/screens/kose.png) |
| **Ara görüntüler** | **Gauss filtresi** | **Matematik modeli** |
| ![Gri analiz ve eşikleme sekmeleri](android/docs/screens/analiz.png) | ![Gauss çekirdeği ve açıklaması](android/docs/screens/gauss.png) | ![Ölçüm, denklem ve geometrik şema](android/docs/screens/formul.png) |

Görseller Türkçe koyu temada kaydedilmiş önceki Lab ekranlarıdır. 3.4.2’de ana ekran kartında yeni logo bulunur. Örnek kartlarında dosya adı da görünür. [Simge ve logo çeşitleri](android/docs/branding) · [Arayüz kodu](android/app/src/main/java/com/fixthephoto/mobile/ui)

1. **Tara** sekmesinden fotoğraf çekin, galeriden bir belge seçin veya dört örnekten birine dokunun. İlk denemede **Eğik belge** ile başlayın. Kamera izni yalnızca çekim için gerekir.
2. **Tarama sonucu** ekranında giriş ve işlenmiş görüntü arasında geçiş yapın. Kenarlar metni kesiyorsa köşeleri elle düzeltin. Gerekirse sayfayı döndürün. Sonucu galeriye kaydedebilir veya paylaşabilirsiniz.
3. **Nasıl çalışır?** ekranında 16 aşamadan birini seçin. **Bu adım** ile tek işlemin etkisini, **Kümülatif** ile o ana kadarki değişimi görün. Analiz katmanını açıp sınırları inceleyin. Formülü büyüterek ölçümlerle karşılaştırın.
4. **Ayarlar** bölümünde işlem modunu seçin. **Ders** ara görselleri ve açıklamaları hazırlar. **Hızlı** süre ölçümüne odaklanır. **Temel matematik** yerel sinir ağlarını devre dışı bırakır. El yazısı için Hızlı veya Ders modunda **Ön işleme → Yön yöntemi → El yazısı** seçin.
5. **Model yanıtlarını karşılaştır** ekranında örneğin “En yüksek değer hangi istasyonda?” diye sorun. Giriş ve sonuç için iki ayrı istek gönderilir. **Geçmiş** üzerinden taramayı açabilir, soruyu düzenleyip yeniden sorabilir veya silebilirsiniz.

### Veriler ve bağlantı

Tarama ve ders anlatımı çevrimdışı çalışır. Geçmiş cihazda tutulur. Tarama silindiğinde ilgili yerel önizlemeler de kaldırılır. Model bağlantısını kullanırsanız seçilen sağlayıcı görüntüleri ve soruyu alır. Hassas belgeler için sağlayıcının veri koşullarını inceleyin. Bağlantı testi küçük bir mavi kare kullanır. Anahtarlar Android Keystore ile korunur. [Sağlayıcılar, model seçimi ve kota bilgileri](android/README.md#model-bağlantısı-ve-sohbet-geçmişi)

### Geliştirme ve ölçümler

3.4.2 uyarlanabilir başlatıcı simgesi, Android 13 temalı simge desteği ve işlemciye özel paketler sunar. 3.4.1’de yapılan bellek iyileştirmelerini ve 3.4.0’daki düşük kontrastlı kenar tespitini içerir. [Model hazırlama ve derleme](android/README.md#derleme-ve-çalıştırma) · [El yazısı deneyi](android/HANDWRITING.md) · [Köşe testleri](android/tools/corners/README.md)

Aşağıdaki araştırma raporu masaüstü yöntemlerini ve önceki deneyleri belgeler. Bu ölçümler doğrudan telefon performansını göstermez.

---

<div align="center">

# Fix the Photo Before Asking the Model

### Scan-app style document rectification for vision-language question answering on phone-captured charts and tables

[![Status](https://img.shields.io/badge/status-in%20development-orange?style=for-the-badge)](#roadmap)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/javadibrahimli/fix-the-photo/tests.yml?branch=main&label=tests&style=for-the-badge)](https://github.com/javadibrahimli/fix-the-photo/actions/workflows/tests.yml)

[![Model](https://img.shields.io/badge/model-Qwen2.5--VL--7B-6f42c1?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
[![Benchmark](https://img.shields.io/badge/benchmark-WildDoc-0a7bbb?style=flat-square)](https://huggingface.co/datasets/ByteDance/WildDoc)
[![Paper](https://img.shields.io/badge/WildDoc-arXiv%202505.11015-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.11015)
[![OpenCV](https://img.shields.io/badge/OpenCV-classical%20CV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

**Javad Ibrahimli** &nbsp;&middot;&nbsp; **Deniz Karhan**

*Advanced Topics in Image Analysis* (CRN 13500) &nbsp;&middot;&nbsp; Fall 2026-2027 &nbsp;&middot;&nbsp; Instructor: Assoc. Prof. Dr. Volkan Müjdat Tiryaki

<br>

[![Proposal](https://img.shields.io/badge/Proposal-PDF-555555?style=for-the-badge)](docs/PROPOSAL.pdf)
[![Paper corners](https://img.shields.io/badge/Paper_corners-Android_3.4.0-146C67?style=for-the-badge)](#paper-corner-detection)
[![Handwriting rotation](https://img.shields.io/badge/Handwriting_rotation-97.68%25-146C67?style=for-the-badge)](#handwriting-rotation)
[![Scan latency](https://img.shields.io/badge/Scan_latency-4.24x-087E78?style=for-the-badge)](#scan-latency-and-output-quality)
[![Progress](https://img.shields.io/badge/Progress-38%25-2457a6?style=for-the-badge)](#overall-progress)
[![Goals](https://img.shields.io/badge/Goals-2ea44f?style=for-the-badge)](#project-goals)
[![Approach](https://img.shields.io/badge/Approach-2ea44f?style=for-the-badge)](#approach)
[![Results](https://img.shields.io/badge/Results-2ea44f?style=for-the-badge)](#results)
[![Roadmap](https://img.shields.io/badge/Roadmap-2ea44f?style=for-the-badge)](#roadmap)
[![Baseline](https://img.shields.io/badge/Baseline-2ea44f?style=for-the-badge)](#baseline)
[![Contributing](https://img.shields.io/badge/Contributing-555555?style=for-the-badge)](CONTRIBUTING.md)

</div>

---

## Paper corner detection

**Android Lab 3.4.0** · [Android project](android/README.md) · [Benchmark and reproduction](android/tools/corners/README.md)

On 192 synthetic pages designed to stress weak boundaries, the detector found **176 pages at IoU ≥ 0.90**, up from 36. The biggest remaining challenge was the combination of low light, creases, folding and partial occlusion. The new detector recovered 15 of those 24 pages.

### How the detector recovers a boundary

When the initial contour search finds no page and reports no ambiguity, [PaperLines](android/app/src/main/java/com/fixthephoto/mobile/data/scan/PaperLines.kt) subtracts a local brightness average and joins aligned segments across gaps. It tests up to 20 candidate lines at a maximum long side of 560 pixels. At 32 positions per edge it compares brightness on opposite sides at offsets of 3, 7 and 13 pixels. Consistent changes across all four sides support a crop. Competing outlines with similar scores cause this step to abstain. No new model is required.

### Accuracy and timing

| Metric | 3.3.0 | 3.4.0 |
|---|---:|---:|
| Synthetic pages meeting the IoU threshold | 36/192 | **176/192** |
| Mean IoU, misses scored as zero | 0.187 | **0.912** |
| False detections on empty scenes | 0/24 | 0/24 |
| Synthetic median / P95, including empty scenes | 70.61 / 103.78 ms | **19.16 / 91.63 ms** |
| WildDoc photos returning a boundary | 97/100 | 97/100 |
| WildDoc median / P95 | 48.88 / 234.67 ms | 46.97 / 262.73 ms |

These are single-pass desktop JVM measurements of corner detection with previews and neural backup disabled. Successful line recovery skips later stages. When evidence is weak, the extra search can increase latency. WildDoc P95 rose by 28.06 ms. The real photos lack verified corner labels, so their detection count measures output availability only.

[Per-image scores](android/tools/corners/results.csv) · [Raw timings](android/tools/corners/timings.csv) · [Test generator](android/tools/corners/cases.py)

## Handwriting rotation

**Android Lab 3.3.0** · [Open the Android project](android/README.md)

**The new method preserved all 140 upright pages and corrected 135 of 140 upside-down pages.**
On these 280 inputs, the number of correct outputs rose from **222 to 275**. The comparison
isolates reading direction. The earlier result reconstructs the pre-OCR decision rule from
desktop scores. It does not measure two Android builds on a phone.

### Before and after

| Before · input | After · model correction |
|:---:|:---:|
| ![Upside-down blue handwritten instructions](docs/assets/rotation/133-before.jpg) | ![The instructions read upright after a half turn](docs/assets/rotation/133-after.jpg) |
| **Short note** · The previous rule chose 270° | **180° clockwise** · The page now reads from top to bottom |
| ![Sideways handwritten study notes with colored headings](docs/assets/rotation/43-before.jpg) | ![Study notes upright with the heading at the top](docs/assets/rotation/43-after.jpg) |
| **Ruled notebook** · Sideways text and colored headings | **90° clockwise** · The lines run horizontally |
| ![Sideways sketch of a target audience diagram](docs/assets/rotation/139-before.jpg) | ![Corrected diagram with Place at the top](docs/assets/rotation/139-after.jpg) |
| **Diagram** · Sparse labels around a central idea | **270° clockwise** · The labels are upright |

<details>
<summary>Five more examples, including an upright page the old rule inverted</summary>

| Case | Before | After |
|:---|:---:|:---:|
| **0°** · Preserve upright notes | ![Upright notes](docs/assets/rotation/109-before.jpg) | ![The same notes with no rotation](docs/assets/rotation/109-after.jpg) |
| **180°** · Cursive exercises | ![Inverted cursive](docs/assets/rotation/142-before.jpg) | ![Corrected cursive](docs/assets/rotation/142-after.jpg) |
| **180°** · Dense writing | ![Inverted notebook](docs/assets/rotation/34-before.jpg) | ![Corrected notebook](docs/assets/rotation/34-after.jpg) |
| **90°** · Sticky note | ![Sideways green note](docs/assets/rotation/143-before.jpg) | ![Upright green note](docs/assets/rotation/143-after.jpg) |
| **270°** · Checklist | ![Sideways list](docs/assets/rotation/50-before.jpg) | ![Corrected list](docs/assets/rotation/50-after.jpg) |

</details>

These selected successes are real English handwriting photographs from
[GNHK](https://github.com/GoodNotes/GNHK-dataset) by Alex W. C. Lee, Jonathan Chung and Marco Lee,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We applied EXIF orientation, resized
the photos and simulated quarter turns. The [gallery generator](android/tools/rotation_examples.py)
applies the angle predicted by the bundled ONNX model and verifies exact pixel equality with
the upright reference before exporting the JPEGs. [Photo credits and row IDs](benchmark/rotation/README.md#gallery-sources)

### What changed in the decision

The earlier rule could skip the document model when it detected too few characters or felt
confident about printed glyphs. A wrong 180° guess could therefore pass unchecked.

1. **Check the page and center.** Score both views at four angles. Align all eight predictions
   in the original coordinate frame. Accept an early decision when both views give the same
   class at least 0.70.
2. **Check local writing if needed.** Compare nine patches with their inverted copies.
   A bias that predicts the same direction on both copies cancels out.
3. **Preserve uncertain pages.** Handwriting mode leaves the photo unchanged when evidence
   is insufficient. A manual turn takes precedence.

### Matched comparison on the same 140 pages

| Input | Earlier rule · before OCR | Handwriting 3.3.0 | Net gain |
|:---|---:|---:|---:|
| Upright | 115/140 · 82.14% | **140/140 · 100%** | +25 |
| Upside down | 107/140 · 76.43% | **135/140 · 96.43%** | +28 |
| **Combined** | **222/280 · 79.29%** | **275/280 · 98.21%** | **+53 · 18.93 pp** |

### All four directions

| Required clockwise correction | Correct output | No decision | Wrong turn applied |
|:---|---:|---:|---:|
| 0° | 140/140 | 5 | 0 |
| 90° | 136/140 | 4 | 0 |
| 180° | 135/140 | 5 | 0 |
| 270° | 136/140 | 4 | 0 |
| **Total** | **547/560 · 97.68%** | **18** | **0** |

The model issued 542 correct turns or explicit keep decisions. Five of the 18 abstentions
preserved upright inputs. The other 13 left an incorrect orientation unresolved.
The first 32 GNHK pages were used for development. Each remaining page contributed four
views, so 560 trials represent 140 distinct pages. No mobile latency, Turkish handwriting,
camera capture or end-to-end OCR claim follows from these results.

**Try it in Android Lab.** Choose **Settings → Preprocessing → Orientation method → Handwriting**
in Fast or Lesson mode. Cue fusion also checks the document when local AI fallback is enabled.
Math only stays model-free. The [desktop speed measurements below](#scan-latency-and-output-quality)
cover a separate pipeline.

[Android build guide](android/README.md) · [Kotlin voting logic](android/app/src/main/java/com/fixthephoto/mobile/data/scan/RotationConsensus.kt) · [Protocol, data and reproduction](benchmark/rotation/README.md)

---

## Scan latency and output quality

**Perspective correction ran 4.24× faster and full scanning ran 2.11× faster.**
Across 100 WildDoc photographs and three pipelines, **all 300 outputs matched** the
[original implementation](https://github.com/javadibrahimli/fix-the-photo/tree/1d03d75)
in shape, pixel bytes and recorded processing decisions.

### Before and after

Lower latency is better. P95 describes the slow end of the distribution across photos.
Speedup divides the original median by the optimized median.

| Pipeline | Before median | After median | Speedup | Before P95 | After P95 | Identical outputs |
|:--|--:|--:|--:|--:|--:|--:|
| Perspective · `rectify` | 102.61 ms | **24.17 ms** | **4.24×** | 170.46 ms | **47.13 ms** | 100/100 |
| Perspective + orientation · `rectify+orient` | 199.81 ms | **94.31 ms** | **2.12×** | 373.23 ms | **261.79 ms** | 100/100 |
| Full scan · `scan` | 375.71 ms | **177.81 ms** | **2.11×** | 768.53 ms | **419.06 ms** | 100/100 |

| Processing step | Before | After |
|:--|:--|:--|
| Perspective correction | GrabCut refined a mask that the warp never used | The warp uses the same four corners and skips mask refinement |
| Page and orientation detection | Independent filters and orientation checks ran sequentially | Workers process independent inputs while preserving candidate order |
| Full scan | Mask refinement preceded orientation and deskew | GrabCut runs alongside geometry. The mask is ready before background removal |
| Color output | Diagnostics, overlays and binary images were always computed | The compact path skips unused outputs. Full reporting retains them |

The test used **50 ChartQA and 50 TableVQA** photos on an Apple M2 running macOS 26.6.2,
with OpenCV 5.0.0 configured for two threads. Each pipeline had one warm-up and one timed
call per photo per revision. Timing starts with a decoded RGB image and ends when the
pipeline returns. Disk I/O, hashing and model inference are excluded. Runs partially
overlapped with other tests, so the timing ratios are estimates. Pixel parity applies to
this sample. We did not rerun VQA or measure energy consumption.

[Raw before](benchmark/before.csv) · [Raw after](benchmark/after.csv) ·
[Paired results](benchmark/optimization.csv) · [Reproduction instructions](benchmark/README.md)

### Apple Vision comparison on macOS

This separate experiment compares page detection and perspective correction only.
Each method processed the same 100 photos three times after warm-up. We took the median
for each photo before calculating the overall median and P95. This explains the small
difference from the single-run perspective result above.

| Method | Median ↓ | P95 ↓ | Candidate returned | Content retained ↑ | Content IoU ↑ |
|:--|--:|--:|--:|--:|--:|
| Apple Vision · document segmentation | **9.20 ms** | 20.82 ms | **100/100** | 95.51% | **83.45%** |
| Apple Vision · rectangle detection | 10.61 ms | **18.02 ms** | 63/100 | 90.17% | 69.17% |
| Fix the Photo · optimized perspective | 24.44 ms | 53.40 ms | 76/100 | **97.32%** | 76.11% |

**Apple Vision was faster.** Document segmentation also matched the reference area
more closely on average. Fix the Photo retained the largest share of reference content.
When detection failed, the analysis used the full frame. This can increase retention
while lowering IoU because the extra background counts against the crop. A returned
candidate alone does not establish a correct detection.

The last two columns use the **73 photos** with automatically registered digital content.
Retention measures intersection divided by reference area. IoU divides intersection by
union. The reference describes printed content, not manually labeled page edges.
Both revisions returned the same recorded corners. The Apple tests used Vision and
Core Image on Mac in a separate session. These measurements do not establish iPhone,
Android, OCR or question-answering performance.

[Apple timings](benchmark/vision.csv) · [Optimized timings](benchmark/rectify.csv) ·
[Per-photo geometry](benchmark/geometry.csv) · [Verification script](benchmark/platforms.py)

---

## Status

The project is under active development. The results in this README are intermediate and will change as the work
continues, so please do not take them as final. The final result will be the frozen system on the full WildDoc test
data (16,000 photos), compared with the WildDoc paper on identical data.

So far the evaluation harness and the baseline are complete and verified. The corrections are implemented (see
[Corrections](#corrections)) and measured stage by stage on the development photos and once on a held-out
2,000-photo subset (see [Overall progress](#overall-progress) and [Results](#results)).

## Overall progress

<div align="center">

<img src="docs/assets/progress.svg" width="820" alt="Qwen2.5-VL-7B accuracy on a bar from 0 to 100. Development photos: checkpoints at 67.8 (raw photo), 72.8 (orientation), 76.8 (page and perspective), 78.5 (decimal-point cue) and 80.3 (bar-chart cue), goal 87.0 for the clean image, 65% of the way. Held-out photos: raw 62.5, now 71.5, goal 86.0, 38% of the way">

</div>

**Goal.** Hand the model each photo so well prepared that its remaining errors are its own, that is, it answers the
photo as well as the original digital image. Progress is the share of the accuracy lost to the photo that the
corrections win back:

`progress = (accuracy after correction - accuracy on the raw photo) / (accuracy on the clean image - accuracy on the raw photo)`

Each checkpoint adds one correction to the previous ones. The upper bar is the development subset, where every
threshold was chosen, so it is optimistic. The lower bar is the held-out 2,000-photo subset, run once with the frozen
system: **38%** so far. The final figure will come from the full WildDoc test data. Accuracy is the format-robust
score (a trailing `%` is ignored) over ChartQA and TableVQA together.

## The problem

People increasingly photograph a chart, a table or a report with their phone and ask an AI model about it.
The standard benchmarks for this task, however, contain almost only clean scans and born-digital images.

[WildDoc](https://arxiv.org/abs/2505.11015) (EMNLP 2025) printed the test documents of ChartQA and TableVQA and
photographed each one four times under real conditions: tilted angles, shadows, glare, creases, screens. Humans
still answer **97.2%** of the questions correctly on these photos, so the information is clearly visible. Every one
of the 20 evaluated models, however, drops sharply.

<div align="center">

**An example from WildDoc.** *What was the 4th most popular emotion?* &nbsp; Correct answer: **Inspired**

<table>
<tr>
<td align="center"><img src="docs/assets/example_clean.jpg" height="210" alt="Clean chart"></td>
<td align="center"><img src="docs/assets/example_photo_a.jpg" height="210" alt="Photo of the printed chart, upside down and tilted"></td>
<td align="center"><img src="docs/assets/example_photo_b.jpg" height="210" alt="Photo of the printed chart, upside down and bent"></td>
<td align="center"><img src="docs/assets/example_photo_c.jpg" height="210" alt="Photo of the chart on a screen"></td>
</tr>
<tr>
<td align="center"><sub>Clean image</sub></td>
<td align="center"><sub>Photo: upside down, tilted</sub></td>
<td align="center"><sub>Photo: upside down, bent</sub></td>
<td align="center"><sub>Photo: screen, frontal</sub></td>
</tr>
<tr>
<td align="center"><b>Inspired</b><br><sub>correct</sub></td>
<td align="center"><b>Connected</b><br><sub>wrong</sub></td>
<td align="center"><b>Connected</b><br><sub>wrong</sub></td>
<td align="center"><b>Inspired</b><br><sub>correct</sub></td>
</tr>
</table>

<sub>Answers of Qwen2.5-VL-7B in our baseline. The information is visible in every photo; the model fails when the page
is upside down or distorted. Images: WildDoc (ByteDance, academic use); chart originally by Pew Research Center, via ChartQA.</sub>

</div>

<div align="center">

| Qwen2.5-VL-7B | Clean image | Phone photo | Loss |
|:---|:---:|:---:|:---:|
| ChartQA | 87.6 | 64.8 | **-22.8** |
| TableVQA | 75.9 | 57.2 | **-18.7** |

<sub>Accuracy in %, as reported in the WildDoc paper.</sub>

</div>

A scanner app such as Adobe Scan solves much of this for human readers: it finds the page, flattens it and
straightens it. Nobody has measured what the same, simple processing does for an AI model.

## Project goals

<div align="center">

*Our aim is to establish, with our own measurements, that the problem is real,*<br>
*and then to prove how much classical rectification actually solves it.*

</div>

<br>

<table>
<tr>
<th width="50%">Part 1 &nbsp;&middot;&nbsp; Is the problem real?</th>
<th width="50%">Part 2 &nbsp;&middot;&nbsp; How well do the methods work?</th>
</tr>
<tr>
<td valign="top">

**Claim.** Vision-language models lose a large share of their accuracy on phone photos of charts and tables,
even though the information is still visible.

**How we test it.** We reproduce the WildDoc measurements independently: our own setup, the official metric, the
clean original image of every question as an upper bound, and a check that our harness changes nothing by itself.

**What counts as proof.** Clean-image scores that match the paper, a scorer that reproduces the published numbers,
and a large, statistically clear gap between clean images and photos.

</td>
<td valign="top">

**Claim.** A simple, fully classical scan-app pipeline (find the page, flatten it, straighten it) recovers a
measurable part of that loss, without changing the model.

**How we test it.** Every method is developed and checked on a fixed 2,000-photo subset and compared photo by photo
with the uncorrected images, alongside a crop-only control that separates geometry from zoom. The final system is
evaluated on the full WildDoc test data, the same 16,000 photos as in the paper.

**What counts as proof.** A gain whose confidence interval excludes zero, a low harm rate, and an explanation of
where and why the method fails.

</td>
</tr>
<tr>
<td align="center"><img src="https://img.shields.io/badge/-confirmed%20on%20our%20baseline-2ea44f?style=flat-square" alt="confirmed"></td>
<td align="center"><img src="https://img.shields.io/badge/-confirmed%20on%20the%20subset,%20full%20test%20running-dbab09?style=flat-square" alt="confirmed on the subset, full test running"></td>
</tr>
</table>

Part 1 is answered by the [baseline](#baseline): on our subset ChartQA falls from 88.3 to 56.1 and TableVQA from
77.5 to 55.5 when the same documents are photographed. Part 2 is the main work of the project.

**What a correction looks like.** The model answers both photos below wrongly as they were captured. The classical
steps find the page, remove the perspective and turn the page upright; the model then gives the same, correct answer
as on the original digital image.

<div align="center">

<img src="docs/assets/example_fixed.jpg" width="900" alt="Two phone photos of bar charts, upside down and turned sideways, that the model answers wrongly; the page found, the perspective removed and the page turned upright, after which the model answers correctly; the original digital image on the right">

<sub>Development photos (not in the evaluation subset), downscaled. Two examples where the system succeeds; the
<a href="#results">results</a> show how often this happens and where it still fails. Intermediate results, not final.</sub>

</div>

### Research questions

| | Part | Question |
|:---:|:---:|:---|
| **RQ0** | 1 | Is the accuracy loss on phone photos real and reproducible with our own setup, and how much of it is a reading error rather than an answer-format error? |
| **RQ1** | 2 | How much of the accuracy and consistency lost on WildDoc photos does scan-app style rectification recover for an open VLM? |
| **RQ2** | 2 | Which part of the gain comes from correcting the geometry, and which part simply from cropping and zooming in on the page? |
| **RQ3** | 2 | When does rectification fail or hurt: crumpled paper, pages without a detectable outline, screen photos? |
| **RQ4** | 2 | How close does a fully classical pipeline come to a commercial scanner app? *(extension)* |

### What we will deliver

<table>
<tr>
<td width="50%" valign="top">

**A rectification module**

A stand-alone, fully classical "photo to scanned page" pipeline built from edge detection, morphology, contour
analysis and homography. Usable on its own, independent of any model.

</td>
<td width="50%" valign="top">

**A measurement**

A careful, statistically tested answer to RQ1-RQ3 on the 16,000 ChartQA and TableVQA phone photos of WildDoc,
including the cases where rectification does not help. Negative results are reported as findings, not hidden.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**An evaluation harness**

Reusable tooling that tests any image correction on WildDoc with the official metric, paired comparisons and
confidence intervals. Adding a new idea takes one file.

</td>
<td width="50%" valign="top">

**Annotated page corners**

Hand-marked page corners for a set of WildDoc photos, so that page detection can be measured directly and
compared by others.

</td>
</tr>
</table>

### Design principles

- **The model stays frozen.** Only its input changes, so every difference is caused by the image processing.
- **When in doubt, do nothing.** If the page cannot be found reliably, the photo is passed through unchanged. A
  wrong warp can destroy a chart.
- **Every comparison is paired.** All runs on a set use the same photos, and statistics are computed on the same
  photo before and after.
- **Every number is traceable.** Each run records its configuration and the exact code version that produced it.

## Approach

```mermaid
flowchart LR
    A[Phone photo] --> B[Page detection<br/><sub>edges, contours,<br/>colour fallback</sub>]
    B --> C{Reliable<br/>quadrilateral?}
    C -- yes --> D[Perspective warp<br/><sub>homography to the<br/>page aspect</sub>]
    C -- no --> F[Keep the photo<br/><sub>and log why</sub>]
    D --> E[Orientation<br/><sub>glyphs, decimal points,<br/>bars</sub>]
    F --> E
    E --> G[Frozen VLM]
    G --> H[Answer]
```

| Step | Technique |
|:---|:---|
| Page detection | Gaussian smoothing, Canny edges, morphological closing, contour and polygon approximation; colour-based paper segmentation as a fallback |
| Sanity checks | Convexity, area share, corner angles; otherwise the photo is left unchanged |
| Perspective warp | Homography to an upright page, either A4 proportions or the aspect ratio of the detected quadrilateral |
| Orientation | Text-line axis from connected components, then three cues tried in order: bottoms of letters align while tops do not; decimal points and commas sit at the bottom of a line; all bars of a chart start from one baseline. Left unchanged when none is clear |

### Why a crop-only control

Rectification also crops away the background, so the chart occupies more of the model's input resolution. Every
rectification result is therefore compared with a crop-only control that cuts the same region without correcting
perspective. This separates the effect of geometry from the effect of zoom (RQ2).

## Corrections

<div align="center">

<img src="docs/assets/scan_example.jpg" width="640" alt="Three phone photos, the perspective-corrected page, and the page after orientation correction">

<sub>Development photos (not in the evaluation subset). Left to right: the photo as the model receives it,
<code>rectify</code>, and <code>rectify+orient</code>.</sub>

</div>

Each correction isolates one effect, so that a change in accuracy can be attributed to it. Corrections chain with
`+` (for example `rectify+orient`) and leave a photo unchanged when their evidence is weak.

| Name | What it does |
|:---|:---|
| `crop` | Cuts the box around the detected page, no warp. Control for the zoom effect of rectification. |
| `rectify` | Warps the detected page quadrilateral to a rectangle (perspective only). |
| `rectify_a4` | As `rectify`, snapped to the A4 ratio when the page looks like a full sheet. |
| `orient` | Turns the image by a quarter turn so that the content is upright, from three classical cues: glyph baselines, decimal points, bar anchoring. |
| `scan` | The full classical pipeline: geometry, orientation, deskew, boundary flattening, conditional photometry. |
| `scan_ocr` | As `scan`, but may ask an installed Tesseract for the reading direction (not purely classical). |

How well the parts work on their own, measured before any model run:

| Part | Test data | Result |
|:---|:---|:---|
| Orientation | 100 clean dev images, each turned by 0, 90, 180, 270 degrees | 91.0% corrected, 0.5% wrong, rest left unchanged |
| Orientation | 296 real dev photos after `rectify`, reference from SIFT registration | Rotated photos: 73.6% corrected, 6.1% wrong, rest left unchanged. Upright photos: 1.5% wrongly turned |
| Orientation | 1,496 held-out photos after `rectify`, same reference | Rotated photos: **65.5%** corrected, 6.7% wrong, rest left unchanged. Upright photos: 6.4% wrongly turned |
| Page detection | 150 held-out photos with hand-labelled corners (Roboflow) | 72.7% accepted; 36% of the accepted pages are wrong, mostly too large |

The algorithms, the reference geometry and all measurement scripts are described in
[docs/preprocessing.md](docs/preprocessing.md).

## Results

The full system (`rectify+orient` with all three orientation cues), frozen on the development subset and run once
on the held-out 2,000-photo subset. Format-robust accuracy, Qwen2.5-VL-7B.

These numbers are intermediate development checks and will change as the work continues. The final result will be
the frozen system on the full WildDoc test data (all 16,000 ChartQA and TableVQA photos, the test data of the WildDoc
paper), see [Roadmap](#roadmap).

<div align="center">

| Held-out subset | Raw photo | Corrected | Change (95% CI) | Clean image | Progress |
|:---|:---:|:---:|:---:|:---:|:---:|
| ChartQA (1,200 photos) | 67.1 | 79.5 | **+12.4** (9.4 to 15.7) | 91.7 | 51% |
| TableVQA (800 photos) | 55.5 | 59.4 | **+3.9** (0.5 to 7.4) | 77.5 | 18% |
| Both | 62.5 | 71.5 | **+9.0** (6.7 to 11.4) | 86.0 | 38% |
| Both, official metric | 55.9 | 64.2 | **+8.3** (6.0 to 10.6) | 84.0 | 29% |

<sub>Paired over the same photos; confidence intervals resample whole questions; McNemar p < 0.001 for ChartQA and
both together, p = 0.007 for TableVQA.</sub>

</div>

**The gain comes from turning rotated photos back.** On the 1,496 photos registered to their clean image:

| Format-robust accuracy | Upright photos (675) | Rotated photos (821) |
|:---|:---:|:---:|
| Raw photo | 79.7 | 54.9 |
| Corrected | 78.2 | 74.9 |

Rotated photos gain 20 points. Upright photos lose 1.5, almost all of it on TableVQA (73.4 to 69.9), where the
page detector sometimes cuts off part of a table and the orientation sometimes turns an upright page.

**Orientation is the largest remaining loss.** On the same held-out photos the orientation step corrects 65.5% of
the rotated photos, turns 6.7% of them wrongly and leaves 27.8% unchanged, and it turns 6.4% of the upright photos.
On the development photos the same code corrects 73.6%, so the development numbers are optimistic here too.

### Improved orientation (`orient_auto`)

An OCR-assisted alternative was added without changing the existing classical `orient` behavior. `orient_auto`
uses local Tesseract orientation detection and compares text readability across four rotations; when the evidence
is insufficient, it falls back to the conservative classical method. The classical fallback now abstains when
text-axis evidence is ambiguous, uses a component-alignment hint only to identify the text axis, and requires
stronger punctuation evidence. The full hybrid pipeline is available as `scan_ocr`; the results above still refer
to the classical `rectify+orient` pipeline.

On photos registered to their clean references, the hybrid method reduced incorrect turns:

| Set (registered photos) | Classical wrong turns | `orient_auto` wrong turns | `orient_auto` outcomes |
|:---|---:|---:|:---|
| Dev (296 of 400) | 6 | **5** | 285 correct, 6 unchanged |
| Main (1,496 of 2,000) | 63 | **20** | 1,432 correct, 44 unchanged |

On the main set this is 43 fewer wrong turns (68% fewer than the classical fallback). `orient_auto` correctly
fixed 95.7% of rotated dev photos and 96.5% of rotated main photos; 98.5% and 98.2% of upright photos, respectively,
stayed upright. These measurements cover only photos with a valid reference registration. Tesseract is optional;
without it the auto variant uses the classical fallback. The main OCR-assisted evaluation took about 53 minutes
locally.

The implementation and validation are in [scan.py](bbl/preprocess/scan.py) (orientation algorithm),
[document_scan.py](bbl/preprocess/document_scan.py) (the `orient_auto`/`scan_ocr` corrections),
[eval_orientation.py](scripts/eval_orientation.py) (selectable evaluation mode), and
[test_scan.py](tests/test_scan.py) (orientation regression tests). Algorithm details and reproducible commands are
in [docs/preprocessing.md](docs/preprocessing.md).

**Better geometry has little left to win.** On the registered development photos, warping each photo onto its clean
image with the SIFT registration gives 87.5, against 84.8 for our corrections and 90.0 for the clean image. A
thin-plate spline that also removes page curvature gives the same 87.5 as a plain homography, so a learned
dewarping model would not help here. The remaining loss is mostly orientation that is still missed and photo
quality (blur, lighting, resolution). Details in [docs/preprocessing.md](docs/preprocessing.md#measurements).

**Not every classical stage helps.** Deskew, background whitening, boundary flattening, denoising, illumination
correction and sharpening on top of the same geometry and orientation lower the development accuracy from 78.5 to
76.8, so they are not part of the evaluated system.

## Roadmap

The aim is the best score we can reach on the WildDoc test data. Ideas are developed on the development photos and
checked on the 2,000-photo subset. The final system is evaluated once on the full test data of the WildDoc paper,
all 16,000 ChartQA and TableVQA photos, so that it can be compared with the paper on identical data.

| | Step | What it gives | Status |
|:---:|:---|:---|:---:|
| **1** | **Measure the problem** | Phone photos lose 32 points on ChartQA and 22 on TableVQA against the clean images; our setup reproduces the paper | ![done](https://img.shields.io/badge/-done-2ea44f?style=flat-square) |
| **2** | **Build the corrections** | Classical page detection, perspective warp and three-cue orientation, each of which can be switched on alone | ![done](https://img.shields.io/badge/-done-2ea44f?style=flat-square) |
| **3** | **First check on unseen photos** | +9.0 points on the 2,000-photo subset, 38% of the loss won back | ![done](https://img.shields.io/badge/-done-2ea44f?style=flat-square) |
| **4** | **Find what is left** | Perfect geometry would add only 2.7 more points; missed and wrong turns are the largest remaining loss | ![done](https://img.shields.io/badge/-done-2ea44f?style=flat-square) |
| **5** | **Raise the score** | The improvements below, each kept only if it helps | ![in progress](https://img.shields.io/badge/-in%20progress-dbab09?style=flat-square) |
| **6** | **Final evaluation** | The frozen system on all 16,000 photos, compared with the WildDoc paper on identical test data | ![in progress](https://img.shields.io/badge/-in%20progress-dbab09?style=flat-square) |
| **7** | **Ablation study** | Each correction on its own and a crop-only control, to show where the gain comes from | ![planned](https://img.shields.io/badge/-planned-lightgrey?style=flat-square) |
| **8** | **Report and public release** | Write-up of the method, the results and the failure cases | ![planned](https://img.shields.io/badge/-planned-lightgrey?style=flat-square) |

**Improvements to try in step 5**

| Idea | Why |
|:---|:---|
| Leave upright photos alone | 6.4% of the upright photos of the subset are turned; when the cues are weak or disagree, keeping the photo as it is is safer |
| A table cue for orientation | Text in table cells is left-aligned with a ragged right edge, and a half turn swaps the two; only 57% of the rotated tables are corrected now |
| A chart-axis cue | The two axes of a chart meet at the bottom left; straight-line detection finds them without reading any text |
| Page detection that keeps the whole table | Reject a page boundary that cuts through text and fall back to the next larger candidate |
| Crop to the content | Spend the model's input resolution on the chart or table rather than on white margins |

Further, if time allows: a second model (InternVL3.5-8B), a comparison with Adobe Scan, and running the corrections
on a phone before the photo is sent to the model.

## Baseline

Before testing any correction we measured the starting point on our 2,000-photo subset, and checked that the
measurement itself can be trusted.

<div align="center">

| Qwen2.5-VL-7B, our subset | Clean image | Phone photo | Loss | Consistency |
|:---|:---:|:---:|:---:|:---:|
| ChartQA | 88.3 | 56.1 | **-32.2** | 33.7 |
| TableVQA | 77.5 | 55.5 | **-22.0** | 31.0 |

<sub>Accuracy in %. Consistency: share of questions answered correctly on all four photos of the same document.</sub>

</div>

### Reliability of our scores

| Check | Result | |
|:---|:---|:---:|
| Our scorer on the official 72B predictions | ChartQA 66.29, TableVQA 64.87 (paper: 66.5, 64.8) | ![match](https://img.shields.io/badge/-match-2ea44f?style=flat-square) |
| Clean images, our setup vs. paper | ChartQA 88.3 vs. 87.6, TableVQA 77.5 vs. 75.9 | ![match](https://img.shields.io/badge/-match-2ea44f?style=flat-square) |
| Harness changes nothing by itself (`identity` vs. `raw`) | 2,000 of 2,000 answers identical | ![match](https://img.shields.io/badge/-match-2ea44f?style=flat-square) |
| TableVQA on photos | 55.5 (95% CI 49.9-60.5) vs. 57.2 in the paper | ![match](https://img.shields.io/badge/-match-2ea44f?style=flat-square) |
| ChartQA on photos | 56.1 (95% CI 51.7-60.4) vs. 64.8 in the paper | ![explained](https://img.shields.io/badge/-explained-dbab09?style=flat-square) |
| Four distinct photos per question | TableVQA: yes. ChartQA: capture 3 is a byte-identical copy of capture 1 for every question | ![dataset issue](https://img.shields.io/badge/-dataset%20issue-dbab09?style=flat-square) |

### Part of the drop is an answer-format error

On photos the 7B model appends a `%` sign to 17.8% of its ChartQA answers, against 3.3% on clean images. The
official metric reads `62%` as 0.62, so a correctly read value of 62 is scored as wrong. Ignoring a trailing `%`
raises ChartQA on photos from 56.1 to **67.1**. Together with our subset being about 3 points harder than the full
benchmark (the official 72B predictions score 63.5 on it against 66.3 overall), this explains the gap to the paper.
We report both the official score and a format-robust score, so that a correction that improves reading can be told
apart from one that only changes the answer format.

### More than half of the photos are rotated

Registering every photo to its clean image (SIFT features, RANSAC homography; valid for 1,496 of the 2,000 photos)
shows that **55% of the photos are not upright**: turned by 90, 180 or 270 degrees, with no EXIF tag to undo it.
The model reads upright photos far better:

| Format-robust accuracy | Upright | Rotated | of which 180 degrees |
|:---|:---:|:---:|:---:|
| ChartQA | 83.7 | 56.9 | 48.6 |
| TableVQA | 73.4 | 50.6 | 49.2 |

On upright photos ChartQA loses 8 points against the clean images (91.7); on rotated photos it loses 35. Turning
the photos back recovers most of this difference, see [Results](#results).

### Duplicate ChartQA captures in the dataset

In the released dataset, the third capture of every ChartQA question is a byte-identical copy of the first one
(2,500 of 2,500 questions; none in TableVQA). The official 72B predictions give identical answers for these two
captures in 100% of the cases, so the published results were computed on the same data. ChartQA consistency is
therefore measured over three distinct photos, and our 2,000-photo subset contains 1,700 distinct photos. We keep
the official setup for comparability and additionally report results with the duplicate removed.

<details>
<summary><b>Per-subset accuracy</b></summary>
<br>

| Subset | Clean image | Phone photo |
|:---|:---:|:---:|
| ChartQA / augmented | 97.3 | 65.5 |
| ChartQA / human | 79.3 | 46.7 |
| TableVQA / fintabnetqa | 100.0 | 62.5 |
| TableVQA / vtabfact | 78.0 | 65.0 |
| TableVQA / vwtq | 64.0 | 45.0 |
| TableVQA / vwtq_syn | 68.0 | 49.5 |

TableVQA accuracy is the mean over its four subsets, as in the official metric. Accuracy also varies across the
captures of the same question (ChartQA 49.7 to 63.3, TableVQA 45.0 to 67.5), which is why all comparisons are
paired and confidence intervals resample whole questions.

</details>

<details>
<summary><b>Deviations from the official evaluation setup</b></summary>
<br>

| Setting | Official (VLMEvalKit) | Ours | Reason |
|:---|:---|:---|:---|
| `max_pixels` | 16384 x 28 x 28 (12.8 MP) | 4096 x 28 x 28 (3.2 MP) | Without flash-attention a 9.4 MP photo needs 52 GB and 409 s on a 24 GB RTX 4090; at 3.2 MP the worst case is 20.1 GB and 2.2 s. Affects 9.2% of the photos. |
| DocVQA answers | not unpacked in the official repo | unpacked, as in VLMEvalKit | The official repo compares against the string form of the answer list. DocVQA is not part of this study. |
| Evaluation set | full benchmark | Development checks on a 2,000-photo stratified subset; the final system on the full benchmark | Compute budget: one run over the full benchmark takes about 20 GPU hours. |

Every run stores its configuration, including `max_pixels` and the git commit, in `results/<subset>/<run>/config.json`.

</details>

<details>
<summary><b>How results are compared</b></summary>
<br>

Each correction is reported against the uncorrected photos (`raw`) with:

| Metric | Meaning |
|:---|:---|
| Accuracy delta | Change in accuracy, with a 95% bootstrap confidence interval over whole questions |
| Gap recovery | `(Acc_corrected - Acc_raw) / (Acc_clean - Acc_raw)`: share of the photo-induced loss that is recovered |
| Harm rate | Share of photos answered correctly before the correction and wrongly after it |
| McNemar's test | Significance of the paired per-photo changes |
| Corner error | Distance between detected and hand-labelled page corners, as % of the image diagonal |
| Run time | Milliseconds per image |

</details>

<details>
<summary><b>How the clean images are matched to the photos</b></summary>
<br>

A WildDoc index has the form `<benchmark>-<subset>-<capture>-<qid>`. The `qid` is the row of the question in the
original test set: the row of the HuggingFace ChartQA test parquet for ChartQA, and the row of the TableVQA-Bench
subset parquet plus a fixed offset for TableVQA (fintabnetqa 0, vtabfact 250, vwtq_syn 500, vwtq 750). With this
mapping the question and answer text agree for 100% of the rows.

</details>

## Team

<div align="center">

**Javad Ibrahimli** &nbsp;&middot;&nbsp; **Deniz Karhan**

</div>

## License and citation

Released under the [GPL-3.0 license](LICENSE), since the scoring code is derived from the GPL-3.0 WildDoc
repository. The datasets keep their own licenses.

<details>
<summary><b>BibTeX for the works this project builds on</b></summary>
<br>

```bibtex
@inproceedings{wang2025wilddoc,
  title     = {WildDoc: How Far Are We from Achieving Comprehensive and Robust Document Understanding in the Wild?},
  author    = {Wang, An-Lan and Tang, Jingqun and Lei, Liao and Feng, Hao and Liu, Qi and Fei, Xiang and Lu, Jinghui and Wang, Han and Liu, Weiwei and Liu, Hao and Liu, Yuliang and Bai, Xiang and Huang, Can},
  booktitle = {Proceedings of EMNLP},
  year      = {2025}
}

@article{qwen2025qwen25vl,
  title   = {Qwen2.5-VL Technical Report},
  author  = {{Qwen Team}},
  journal = {arXiv preprint arXiv:2502.13923},
  year    = {2025}
}

@inproceedings{masry2022chartqa,
  title     = {ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning},
  author    = {Masry, Ahmed and Long, Do Xuan and Tan, Jia Qing and Joty, Shafiq and Hoque, Enamul},
  booktitle = {Findings of ACL},
  year      = {2022}
}

@article{kim2024tablevqa,
  title   = {TableVQA-Bench: A Visual Question Answering Benchmark on Multiple Table Domains},
  author  = {Kim, Yoonsik and Yim, Moonbin and Song, Ka Yeon},
  journal = {arXiv preprint arXiv:2404.19205},
  year    = {2024}
}
```

</details>

<div align="center">
<br>
<sub>Advanced Topics in Image Analysis &middot; Fall 2026-2027</sub>
</div>
