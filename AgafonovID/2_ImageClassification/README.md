# Практическая работа №2. Классификация изображений с использованием OpenCV

## Постановка задачи

Цель работы — разработать приложение для классификации изображений архитектурных
сооружений на основе подхода «мешок визуальных слов» (bag-of-words, BoW).
Приложение использует классические локальные признаки OpenCV (SIFT, ORB) и
признаки, извлекаемые с заданных слоёв предварительно обученных свёрточных
нейронных сетей PyTorch (ResNet18, EfficientNet-B0).

Скрипт поддерживает три режима:

- `train` — построение словаря визуальных слов, вычисление BoW-гистограмм,
  обучение классификатора и сохранение модели;
- `test` — загрузка модели, оценка точности на тестовой выборке, отчёт по классам
  и, опционально, матрица ошибок;
- `predict` — классификация одного изображения с визуализацией BoW-гистограммы.

## Набор данных

Набор данных хранится вне репозитория. Путь передаётся в скрипт через аргумент
`--data`. Ожидаемая структура:

```text
Dataset/
├── README.docx
├── trainval/
│   ├── ExtDataset/          # внешние фотографии, 28 классов
│   └── NNSUDataset/         # фотографии авторов набора, 00_Other + 12 классов
└── test/
    ├── ExtDataset/          # внешние фотографии, 29 классов
    └── NNSUDataset/         # только часть классов
```

Всего используется 29 классов: `00_Other` и 28 достопримечательностей.
В `trainval` — 1333 изображения, в `test` — 2354 изображения. Классы
неравномерны, а в `NNSUDataset/test` присутствует только часть классов.
Загрузчик объединяет `ExtDataset` и `NNSUDataset`, пропускает отсутствующие
директории и поддерживает ограничения `--max-per-class` и `--limit` для
быстрых экспериментов.

## Использованные алгоритмы

### SIFT

Изображение уменьшается с сохранением пропорций (по умолчанию до 640 px по
большей стороне), переводится в градации серого. Ключевые точки и 128-мерные
дескрипторы вычисляются через `cv2.SIFT_create(nfeatures=1000)` и
`detectAndCompute`. Затем применяется RootSIFT-нормализация: L1-нормировка
дескриптора и поэлементное извлечение квадратного корня. Это делает евклидово
расстояние между дескрипторами ближе к ядру Хеллингера и обычно немного
повышает качество BoW.

### ORB

ORB использует FAST для поиска углов и rBRIEF для описания окрестности.
Дескриптор ORB — бинарный, 32 байта (256 бит). Так как `KMeans` в
scikit-learn работает с евклидовым расстоянием, бинарные дескрипторы
разворачиваются в 256 float-признаков со значениями 0/1. Это приближение:
строго для бинарных признаков больше подходит расстояние Хэмминга
(K-medoids / Hamming), но для BoW с K-средних такой вариант остаётся
работоспособным и совместимым с общим пайплайном. В README это ограничение
отмечено отдельно.

### ResNet18

Используются веса `ResNet18_Weights.IMAGENET1K_V1`. Изображение:

1. уменьшается так, чтобы меньшая сторона стала равна `input_size + 32`;
2. центрально обрезается до `input_size × input_size` (по умолчанию 224 × 224);
3. переводится из BGR в RGB;
4. нормализуется по среднему и стандартному отклонению ImageNet;
5. приводится к тензору `1 × 3 × H × W`.

Признаки берутся с слоя `layer4`. Выход слоя имеет вид `1 × 512 × 7 × 7`;
пространственные позиции рассматриваются как 49 локальных дескрипторов
размерности 512. Каждый дескриптор L2-нормируется. Сеть работает в режиме
`eval()` без вычисления градиентов.

### EfficientNet-B0

Используются веса `EfficientNet_B0_Weights.IMAGENET1K_V1`. Препроцессинг
аналогичен ResNet18: resize, center crop, RGB, ImageNet-нормализация.
Признаки берутся с слоя `features.8`; выход `1 × 1280 × 7 × 7` превращается
в 49 дескрипторов размерности 1280, после чего каждый дескриптор
L2-нормируется.

### Bag of Words

1. Из части обучающих изображений извлекаются дескрипторы. Количество
   изображений ограничивается `--vocab-images`, общее число дескрипторов —
   `--max-descriptors`.
2. По дескрипторам обучается `MiniBatchKMeans` с `K = --vocab-size`.
   Центры кластеров образуют словарь визуальных слов.
3. Для каждого изображения все его дескрипторы относятся к ближайшему слову,
   после чего строится гистограмма длиной `K`.
4. Гистограмма L1-нормируется. По умолчанию дополнительно применяется
   поэлементный квадратный корень (Hellinger-преобразование); его можно
   отключить флагом `--no-sqrt-hist`.
5. На гистограммах обучается классификатор.

### Классификаторы

- `svm` — `LinearSVC` со стандартизацией признаков (`StandardScaler`);
- `random_forest` — `RandomForestClassifier` со стандартизацией признаков;
- `logreg` — `LogisticRegression` (дополнительный вариант, который хорошо
  подходит для разреженных BoW-гистограмм SIFT/ORB).

По умолчанию используется SVM. Все классификаторы поддерживают
`predict` и `decision_function`/`predict_proba`, поэтому в режиме `predict`
можно вывести top-k классов.

## Программная реализация

```text
2_ImageClassification/
├── environment.yml       # conda-окружение
├── README.md
├── .gitignore
├── main.py               # CLI, логирование, выбор режима
├── data.py               # read_image, DataLoader, LandmarksDataLoader
├── extractors.py         # FeatureExtractor, SIFT/ORB, ResNet18/EfficientNet-B0
├── bow.py                # BagOfWords, словарь, гистограммы, классификатор
├── visualization.py      # гистограммы, изображение + гистограмма, confusion matrix
├── pipelines.py          # run_train, run_test, run_predict
└── utils.py              # seed, таймеры, создание директорий, логирование
```

### Основные классы и функции

| Модуль | Сущность | Назначение |
|---|---|---|
| `data.py` | `read_image` | Чтение BGR-изображения через `imdecode` (корректно работает с кириллическими путями) |
| `data.py` | `DataLoader` | Абстрактный интерфейс загрузчика |
| `data.py` | `LandmarksDataLoader` | Загрузка `trainval`/`test`, объединение `ExtDataset` и `NNSUDataset` |
| `extractors.py` | `FeatureExtractor` | Абстрактный интерфейс `detect_and_compute` и фабрика `create` |
| `extractors.py` | `ClassicalExtractor` | Общая обвязка для SIFT/ORB |
| `extractors.py` | `SiftExtractor`, `OrbExtractor` | Классические дескрипторы OpenCV |
| `extractors.py` | `CnnExtractorBase` | Препроцессинг, выбор слоя, извлечение и L2-нормировка дескрипторов |
| `extractors.py` | `ResNet18Extractor`, `EfficientNetB0Extractor` | Признаки с `layer4` и `features.8` |
| `bow.py` | `BagOfWords` | Словарь, гистограммы, обучение, предсказание, save/load |
| `visualization.py` | `plot_histogram` | Отрисовка BoW-гистограммы |
| `visualization.py` | `visualize_image_with_histogram` | Изображение + гистограмма |
| `visualization.py` | `plot_confusion_matrix` | Матрица ошибок |
| `pipelines.py` | `run_train`, `run_test`, `run_predict` | Пайплайны режимов |
| `main.py` | `cli_argument_parser`, `main` | Разбор аргументов и запуск |

Модель сохраняется в joblib-файл и содержит:

- имя и параметры экстрактора (сама torch-модель не сохраняется, она
  создаётся заново при загрузке);
- центры слов (`MiniBatchKMeans`);
- обученный классификатор;
- список классов;
- флаг `sqrt_hist` и метаданные обучения.

## Установка и запуск

Все команды ниже выполняются из директории `AgafonovID/2_ImageClassification`.

### 1. Окружение

```bash
conda env create -f environment.yml
conda activate cv_lab2
```

Если PyTorch нужен с поддержкой CUDA, его следует установить отдельно
по инструкции с сайта PyTorch; по умолчанию на Windows устанавливается
CPU-сборка, которой достаточно для этой работы.

> Примеры команд ниже приведены в bash-синтаксисе. В PowerShell используйте
> обратный апостроф для переноса строки или записывайте команду в одну строку.

### 2. Обучение

SIFT + BoW + SVM:

```bash
python main.py train \
  --data "D:\studies\4\компзрение\Dataset" \
  --extractor sift \
  --classifier svm \
  --vocab-size 500 \
  --vocab-images 300 \
  --max-descriptors 100000 \
  --model models/sift_svm.joblib
```

Лучший результат на первом этапе — SIFT + RootSIFT + BoW (K=1000) + LogReg:

```bash
python main.py train \
  --data "D:\studies\4\компзрение\Dataset" \
  --extractor sift \
  --classifier logreg \
  --vocab-size 1000 \
  --vocab-images 500 \
  --max-descriptors 200000 \
  --image-size 640 \
  --nfeatures 1000 \
  --model models/sift_logreg_k1000.joblib
```

Быстрый smoke-тест на маленькой подвыборке:

```bash
python main.py train \
  --data "D:\studies\4\компзрение\Dataset" \
  --extractor sift \
  --max-per-class 3 \
  --vocab-images 20 \
  --vocab-size 50 \
  --model models/sift_smoke.joblib
```

ORB:

```bash
python main.py train \
  --data "D:\studies\4\компзрение\Dataset" \
  --extractor orb \
  --classifier svm \
  --vocab-size 500 \
  --model models/orb_svm.joblib
```

ResNet18:

```bash
python main.py train \
  --data "D:\studies\4\компзрение\Dataset" \
  --extractor resnet18 \
  --classifier svm \
  --vocab-size 500 \
  --input-size 224 \
  --model models/resnet18_svm.joblib
```

EfficientNet-B0:

```bash
python main.py train \
  --data "D:\studies\4\компзрение\Dataset" \
  --extractor efficientnet_b0 \
  --classifier svm \
  --vocab-size 500 \
  --input-size 224 \
  --model models/efficientnet_b0_svm.joblib
```

### 3. Тестирование

```bash
python main.py test \
  --data "D:\studies\4\компзрение\Dataset" \
  --model models/sift_logreg_k1000.joblib \
  --output outputs/sift_logreg_k1000_test.csv \
  --confusion-matrix outputs/sift_logreg_k1000_confusion.png
```

В консоль выводятся accuracy, отчёт по классам (`precision`, `recall`, `f1-score`)
и, при указании `--confusion-matrix`, сохраняется матрица ошибок.

### 4. Классификация одного изображения

```bash
python main.py predict \
  --model models/sift_logreg_k1000.joblib \
  --image "D:\studies\4\компзрение\Dataset\test\ExtDataset\01_NizhnyNovgorodKremlin\10481_0.jpg" \
  --save-dir outputs \
  --top-k 5 \
  --no-show
```

Результат — предсказанный класс, top-k классов со scores и PNG-файл
с изображением и BoW-гистограммой.

## Результаты

Таблица результатов первого этапа. В Git не коммитятся `outputs/` и
промежуточные модели; две основные модели (`models/sift_svm.joblib` и
`models/sift_logreg_k1000.joblib`) разрешены в `.gitignore` и могут быть
добавлены вручную. Остальные артефакты генерируются командами выше.

| Метод | Классификатор | K | Accuracy | Время train + test |
|---|---|---:|---:|---:|
| SIFT | SVM | 500 | 0.4435 | 3 мин 16 с + 3 мин 45 с |
| SIFT | LogReg | 1000 | **0.6262** | 2 мин 31 с + 3 мин 32 с |
| ORB | SVM | 500 | — | — |
| ResNet18 | SVM | 500 | — | — |
| EfficientNet-B0 | SVM | 500 | — | — |

Лучший результат первого этапа — SIFT + RootSIFT + BoW (K=1000) + LogReg:
accuracy 0.6262, macro F1 0.62. Baseline SIFT + SVM (K=500) даёт 0.4435;
увеличение словаря и выбор LogReg для разреженных гистограмм заметно
улучшают качество. ORB, ResNet18 и EfficientNet-B0 реализованы и проверены
smoke-тестами на маленькой подвыборке; их полное обучение — следующий этап.

## Ограничения и направления развития

- ORB использует бинарные дескрипторы; K-средних с евклидовым расстоянием —
  приближение. Для улучшения можно перейти к Hamming/K-medoids или
  использовать `cv2.BOWKMeansTrainer` с предварительным преобразованием.
- Датасет несбалансирован, а `00_Other` представлен небольшим числом
  изображений. Для анализа качества полезно смотреть не только accuracy,
  но и macro F1 / balanced accuracy.
- PCA перед K-средних пока не используется. Для CNN-признаков больших
  размерностей её можно добавить для ускорения и снижения памяти.
- Дальнейшие улучшения: подбор `K`, Hamming/K-medoids для ORB, spatial
  pyramid BoW, fine-tuning CNN, аугментации, ResNet50/DINOv2, кросс-валидация
  и развёрнутый анализ ошибок.
