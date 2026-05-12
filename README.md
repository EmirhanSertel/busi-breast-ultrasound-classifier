# BUSI Breast Ultrasound Classifier

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Accuracy](https://img.shields.io/badge/Validation_Accuracy-93.59%25-22C55E?style=for-the-badge)

ResNet18 transfer-learning project for classifying BUSI breast ultrasound images into three categories: `benign`, `malignant`, and `normal`.

> This project is for educational and research purposes only. It is not a medical diagnosis tool.

![Validation performance](assets/performance.svg)

## Sample Images

Small sample images are included only to make the repository easier to preview. The full dataset is not stored in this repository.

| Benign | Malignant | Normal |
|---|---|---|
| <img src="assets/sample-benign.png" width="230" alt="Benign ultrasound sample"> | <img src="assets/sample-malignant.png" width="230" alt="Malignant ultrasound sample"> | <img src="assets/sample-normal.png" width="230" alt="Normal ultrasound sample"> |

## Results

Validation result on a fixed 80/20 stratified split:

| Metric | Score |
|---|---:|
| Accuracy | **93.59%** |
| Correct predictions | **146 / 156** |
| Benign recall | **90.80%** |
| Malignant recall | **95.24%** |
| Normal recall | **100.00%** |

Confusion matrix, rows are true labels and columns are predicted labels:

|  | Benign | Malignant | Normal |
|---|---:|---:|---:|
| Benign | 79 | 5 | 3 |
| Malignant | 2 | 40 | 0 |
| Normal | 0 | 0 | 27 |

## Dataset

The dataset is not uploaded to GitHub because it is a large external artifact.

Dataset source:
[BUSI Breast Ultrasound Images Dataset on Kaggle](https://www.kaggle.com/datasets/subhajournal/busi-breast-ultrasound-images-dataset)

Expected local layout:

```text
Dataset_BUSI_with_GT/
  benign/
  malignant/
  normal/
```

By default the scripts look for the dataset at:

```text
../emirkansertespit/Dataset_BUSI_with_GT
```

You can also pass a custom path with `--data-dir`.

## Project Layout

```text
emirtodev/
  assets/
    performance.svg
    sample-benign.png
    sample-malignant.png
    sample-normal.png
  busi_common.py
  train.py
  evaluate.py
  predict.py
  test.py
  requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Training

```bash
python train.py --epochs 30 --batch-size 16
```

The best checkpoint is saved to:

```text
models/busi_resnet18_best.pth
```

## Evaluation

```bash
python evaluate.py --model-path models/busi_resnet18_best.pth
```

## Prediction

```bash
python predict.py path/to/image.png --model-path models/busi_resnet18_best.pth
```

---

# BUSI Meme Ultrasonu Sınıflandırıcı

BUSI meme ultrason görüntülerini `benign`, `malignant` ve `normal` olarak sınıflandıran ResNet18 tabanlı PyTorch projesi.

> Bu proje eğitim ve araştırma amacıyla hazırlanmıştır. Tıbbi tanı aracı değildir.

## Örnek Görseller

Repository içinde sadece ön izleme için birkaç küçük örnek görsel bulunur. Datasetin tamamı GitHub'a yüklenmez.

| Benign | Malignant | Normal |
|---|---|---|
| <img src="assets/sample-benign.png" width="230" alt="Benign ultrason örneği"> | <img src="assets/sample-malignant.png" width="230" alt="Malignant ultrason örneği"> | <img src="assets/sample-normal.png" width="230" alt="Normal ultrason örneği"> |

## Sonuçlar

Sabit 80/20 stratified validation bölünmesindeki sonuç:

| Metrik | Skor |
|---|---:|
| Doğruluk | **93.59%** |
| Doğru tahmin | **146 / 156** |
| Benign recall | **90.80%** |
| Malignant recall | **95.24%** |
| Normal recall | **100.00%** |

Confusion matrix, satırlar gerçek sınıfı, sütunlar tahmin edilen sınıfı gösterir:

|  | Benign | Malignant | Normal |
|---|---:|---:|---:|
| Benign | 79 | 5 | 3 |
| Malignant | 2 | 40 | 0 |
| Normal | 0 | 0 | 27 |

## Dataset

Dataset büyük olduğu için GitHub'a yüklenmez. README içinde kaynak linki verilir.

Dataset kaynağı:
[Kaggle BUSI Breast Ultrasound Images Dataset](https://www.kaggle.com/datasets/subhajournal/busi-breast-ultrasound-images-dataset)

Beklenen lokal klasör yapısı:

```text
Dataset_BUSI_with_GT/
  benign/
  malignant/
  normal/
```

Scriptler varsayılan olarak dataset'i burada arar:

```text
../emirkansertespit/Dataset_BUSI_with_GT
```

Farklı bir konum kullanmak için `--data-dir` parametresi verilebilir.

## Kurulum

```bash
pip install -r requirements.txt
```

## Eğitim

```bash
python train.py --epochs 30 --batch-size 16
```

En iyi checkpoint şu konuma kaydedilir:

```text
models/busi_resnet18_best.pth
```

## Değerlendirme

```bash
python evaluate.py --model-path models/busi_resnet18_best.pth
```

## Tek Görsel Tahmini

```bash
python predict.py path/to/image.png --model-path models/busi_resnet18_best.pth
```
