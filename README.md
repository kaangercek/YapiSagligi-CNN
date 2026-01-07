# Surface Crack Detection (Beton Çatlak Tespiti)

Bu proje, beton yüzey görüntülerinden **çatlak var / çatlak yok** sınıflandırması yapmak için PyTorch ile geliştirilmiş bir CNN modeli ve Flask tabanlı basit bir arayüz içerir.

---

## Veri Seti Açıklaması

Bu projede Kaggle'dan indirilen ve aşağıdaki klasör yapısına sahip bir görüntü veri seti kullanılmıştır:

```
YapiSagligi-CNN/
  dataset/
    Negative/
    Positive/
```

- **`Negative/`**: Çatlak olmayan (sağlam yüzey) görüntüler
- **`Positive/`**: Çatlak içeren görüntüler

Veri seti toplamda **40.000** örnek içermektedir:

- `Negative`: 20.000
- `Positive`: 20.000

> Not: Model eğitiminde `ImageFolder` alfabetik sıralama ile sınıfları indeksler. Bu nedenle sınıf indeksleri aşağıdaki gibidir:
>
>- `Negative` -> `0`
>- `Positive` -> `1`

Arayüzde kullanıcıya daha anlaşılır olması için bu etiketler şu şekilde gösterilir:

- `Negative` -> **Çatlak Yok**
- `Positive` -> **Çatlak Var**

---

## Ön İşleme (Preprocessing)

Tüm görüntüler eğitim/test sırasında aynı şekilde ön işlenmiştir:

- Görüntüler **224x224** boyutuna getirilir (`Resize(224,224)`).
- `ToTensor()` ile tensora dönüştürülür.
- ImageNet ortalama ve standart sapmaları ile normalize edilir:

```
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

---

## Veri Bölme (Train/Validation/Test)

Eğitim sırasında veri seti aşağıdaki oranlarla bölünmüştür:

- **Train**: %70
- **Validation**: %15
- **Test**: %15

Hızlı denemeler için, her sınıftan belirli sayıda örnek alınabilen bir mod eklenmiştir:

- Örnek: `--samples-per-class 500` => toplam ~1000 görsel

---

## Model Mimarisi (CNN)

Model: **SimpleCNN**

Bu mimari, temel ama etkili bir CNN yapısıdır ve şu bileşenleri içerir:

- **Convolution (Conv2d)** katmanları: görüntüden özellik çıkarımı
- **MaxPooling**: uzamsal boyutu düşürme (hesabı hızlandırma ve özetleme)
- **Dropout**: overfitting'i azaltma
- **Fully Connected (Linear)**: sınıflandırma

### Katman Akışı

Girdi: `3 x 224 x 224`

- Conv(3→32) + ReLU + MaxPool  -> `32 x 112 x 112`
- Conv(32→64) + ReLU + MaxPool -> `64 x 56 x 56`
- Conv(64→128) + ReLU + MaxPool -> `128 x 28 x 28`
- Conv(128→256) + ReLU + MaxPool -> `256 x 14 x 14`

Daha sonra flatten:

- `256 x 14 x 14` -> `256*14*14 = 50176`

Classifier:

- Dropout(0.5)
- Linear(50176 → 256) + ReLU
- Dropout(0.3)
- Linear(256 → 2)

Kayıp fonksiyonu:

- `CrossEntropyLoss`

Optimizer:

- `Adam(lr=1e-3)`

---

## Eğitim (Training)

Eğitim scripti:

- `train_cnn.py`

Örnek komut:

```powershell
python train_cnn.py --samples-per-class 500 --epochs 10
```

Eğitim sonunda:

- Model `outputs/model.pth` olarak kaydedilir.
- Eğitim grafikleri `outputs/loss_accuracy.png` olarak kaydedilir.

---

## Eğitim Grafikleri

Aşağıdaki grafik, epoch bazında **Loss** ve **Accuracy** değişimini göstermektedir:

![Loss ve Accuracy](outputs/loss_accuracy.png)

---

## Test (Değerlendirme)

Test scripti:

- `test_cnn.py`

Örnek komut:

```powershell
python test_cnn.py
```

Test sonunda:

- `outputs/test_report.txt` dosyası oluşturulur.
- Confusion Matrix görseli `outputs/confusion_matrix.png` olarak kaydedilir.

### Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

### Başarı Metrikleri

Bu rapor `outputs/test_report.txt` dosyasından alınmıştır (hızlı mod: her sınıftan 500 örnek):

- **Test Accuracy**: **0.9867**

Sınıf bazlı özet:

- **Negative (Çatlak Yok)**
  - Precision: 0.9744
  - Recall: 1.0000
  - F1: 0.9870
- **Positive (Çatlak Var)**
  - Precision: 1.0000
  - Recall: 0.9730
  - F1: 0.9863

---

## Flask Arayüz

Arayüz scripti:

- `app.py`

Çalıştırma:

```powershell
python app.py
```

Tarayıcı:

- `http://127.0.0.1:5000`

Arayüzde:

- Görsel yükleyerek tek bir görüntü için **Çatlak Var / Çatlak Yok** tahmini alınır.

---

## Çıktılar (outputs/)

Bu klasörde oluşturulan dosyalar:

- `model.pth`: eğitilmiş model checkpoint
- `loss_accuracy.png`: eğitim grafikleri
- `confusion_matrix.png`: test confusion matrix
- `test_report.txt`: test metrik raporu
