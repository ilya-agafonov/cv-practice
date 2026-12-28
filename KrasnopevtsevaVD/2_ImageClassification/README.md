# Практическая работа №2. Классификация изображений методом «мешок визуальных слов» (BoW)

Приложение классифицирует фотографии архитектурных достопримечательностей городов РФ (29 классов) по схеме «мешок слов» (bag-of-words, BoW). Признаки извлекаются двумя классическими методами (**SIFT** и **ORB**, OpenCV) и с промежуточных слоёв двух предобученных CNN (**AlexNet** и **ResNet-101**, PyTorch). Классификатор — случайный лес (`RandomForestClassifier`) или SVM (`SVC` с RBF-ядром).

## Постановка задачи

Изображение — набор интенсивностей пикселей $I = (I_{ij}^k)$, $0 \le i < w$, $0 \le j < h$, $0 \le k < K$. Множество классов $C = \{0, \dots, N-1\}$, $N = 29$ (`00_Other` + 28 достопримечательностей). Нужно найти отображение $\varphi: I \to C$.

**Метрика** — top-1 accuracy: доля изображений тестовой выборки, где предсказанный класс совпал с истинным.

## Алгоритм BoW

1. Для каждого изображения извлекается $n_i$ локальных дескрипторов размерности $d$ (матрица $n_i \times d$).
2. **Словарь**: все дескрипторы train объединяются и кластеризуются `MiniBatchKMeans` ($K$ кластеров, `batch_size=4096`, `n_init=3`, подвыборка `max_descriptors=150000`, `random_state=42`). Центры кластеров — словарь $K \times d$.
3. **Гистограмма**: каждый дескриптор относится к ближайшему центроиду (hard assignment, евклидово расстояние), частоты считаются `np.bincount` и L1-нормируются ($\sum w_m = 1$). При отсутствии дескрипторов — нулевой вектор.
4. **Классификация**: `RandomForestClassifier(n_estimators=500, random_state=42)` или `SVC(kernel="rbf", probability=True, random_state=42)` на гистограммах.

### Классические экстракторы (OpenCV)

Предобработка: BGR → grayscale (`cv2.COLOR_BGR2GRAY`), пропорциональное сжатие `INTER_AREA` до `max_side=800`.

- **SIFT** (`nfeatures=1000`): пирамида гауссианов и DoG, поиск экстремумов среди 26 соседей, фильтрация по контрасту и границам, ориентация по гистограмме градиентов (36 бинов), дескриптор — 16 регионов `4x4` × 8 бинов = 128 `float32`. Опционально RootSIFT (L1 + sqrt).
- **ORB** (`nfeatures=1000`, `fast_threshold=10`): FAST-детектор по пирамиде масштабов, ранжирование по Харрису, ориентация через моменты яркости, rotated BRIEF (256 бит), распаковка `np.unpackbits` в 256 `float32` из 0/1 (квадрат L2 = расстояние Хэмминга).

### Нейросетевые экстракторы (PyTorch / torchvision)

Перенос обучения: свёрточная часть ImageNet-модели с замороженными весами, снятие feature map с выбранного слоя через `create_feature_extractor`. Выход слоя — `1 x C x H x W`; каждая пространственная позиция `(h, w)` — локальный дескриптор размерности $d = C$, всего $n_i = H \cdot W$ дескрипторов.

Предобработка (`CnnExtractorBase.preprocess`): BGR → RGB, resize до `input_size x input_size` (`INTER_AREA`), `/255.0`, нормализация ImageNet ($\mu=(0.485, 0.456, 0.406)$, $\sigma=(0.229, 0.224, 0.225)$), `HWC -> CHW`, батч `1 x 3 x S x S`, `eval()` и `torch.no_grad()`.

Постпроцессинг (`CnnExtractorBase.postprocess`): `C x H x W -> (H*W) x C`, перенос на CPU, `float32`, L2-нормировка каждого дескриптора (нулевые векторы не делятся на 0).

- **AlexNet** (`AlexNet_Weights.IMAGENET1K_V1`): слой по умолчанию `features.11` (conv5 + ReLU, до последнего maxpool), `1 x 256 x 13 x 13` → `169 x 256` при входе 224. Слой меняется через `--layer`.
- **ResNet-101** (`ResNet101_Weights.IMAGENET1K_V2`): слой по умолчанию `layer3`, `1 x 1024 x 14 x 14` → `196 x 1024` при входе 224. Слой меняется через `--layer`.

## Набор данных

```text
Dataset/
  trainval/
    NNSUDataset/<NN_ClassName>/*.jpg
    ExtDataset/<NN_ClassName>/*.jpg      (+ refs.csv — игнорируется)
  test/
    NNSUDataset/<NN_ClassName>/*.jpg
    ExtDataset/<NN_ClassName>/*.jpg
```

Классы — подпапки внутри источников `NNSUDataset` и `ExtDataset`; порядок лексикографический (`00_Other`, `01_NizhnyNovgorodKremlin`, …, `28_StPeterSaviorOnSpilledBlood`). Метка класса — индекс в этом порядке. `refs.csv` игнорируется, так как не является изображением.

## Установка

```bash
python -m venv venv
venv/Scripts/python -m pip install -r requirements.txt
```

`requirements.txt`: `numpy>=1.26`, `opencv-python>=4.9`, `scikit-learn>=1.4`, `matplotlib>=3.8`, `joblib>=1.3`, `torch>=2.2`, `torchvision>=0.17`.

Для CUDA: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`. Проверка: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

## Запуск

Все команды — из директории `2_ImageClassification`.

```bash
# Обучение
venv/Scripts/python main.py train --data-root dataset --extractor sift --vocab-size 300 --classifier rf --device cpu --model-path models/sift_rf_k300.pkl
venv/Scripts/python main.py train --data-root dataset --extractor orb --vocab-size 300 --classifier rf --device cpu --model-path models/orb_rf_k300.pkl
venv/Scripts/python main.py train --data-root dataset --extractor alexnet --layer features.11 --input-size 224 --vocab-size 300 --classifier rf --device cuda --model-path models/alexnet_rf_k300.pkl
venv/Scripts/python main.py train --data-root dataset --extractor resnet101 --layer layer3 --input-size 224 --vocab-size 1000 --classifier rf --device cuda --model-path models/resnet101_rf_k1000.pkl
venv/Scripts/python main.py train --data-root dataset --extractor resnet101 --layer layer3 --input-size 224 --vocab-size 1000 --classifier svm --device cuda --model-path models/resnet101_svm_k1000.pkl

# Тестирование (экстрактор, слой и словарь берутся из модели)
venv/Scripts/python main.py test --data-root dataset --model-path models/resnet101_rf_k1000.pkl --device cuda

# Предсказание одного изображения
python main.py predict --model-path models/resnet101_rf_k1000.pkl --device cuda --image .\myphoto.png --output-dir results   
```

### Аргументы CLI

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--mode`, `-m` | — (обязательный) | `train`, `test` или `predict` |
| `--extractor`, `-e` | `sift` | `sift`, `orb`, `alexnet`, `resnet101` |
| `--layer` | `None` (`features.11` / `layer3`) | имя узла CNN с выходом `N x C x H x W` |
| `--input-size` | `224` | сторона квадратного входа CNN |
| `--vocab-size`, `-k` | `300` | число визуальных слов $K$ |
| `--max-descriptors` | `150000` | лимит дескрипторов для K-средних |
| `--classifier` | `rf` | `rf` или `svm` |
| `--data-root`, `-d` | `../../Dataset` | корень набора данных |
| `--model-path`, `-p` | `models/<extractor>_<classifier>_k<K>.pkl` | путь к модели |
| `--image`, `-i` | — | путь к изображению для `predict` |
| `--output-dir`, `-o` | `results/` | директория для графиков (`predict`) |
| `--device` | `cuda` | `cuda` или `cpu` |
| `--top-k` | `5` | число классов для вывода в `predict` |
| `--show` | выкл. | показать графики в окне (`predict`) |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `--log-file` | нет | дополнительный файл логов |

### Результаты по режимам

- `train` — файл модели `models/*.pkl` (словарь + классификатор + параметры экстрактора + имена классов), train accuracy в логе.
- `test` — `Top-1 accuracy` в логе.
- `predict` — предсказанный класс и top-K в логе, графики `results/<image>_<model>_hist.png` и `results/<image>_<model>_result.png`.

## Программная реализация

| Модуль | Основные классы и функции | Назначение |
|---|---|---|
| `bag_of_words.py` | `BagOfWords`, `extract_all` | Словарь (`MiniBatchKMeans`), L1-гистограммы, классификатор, save/load (`joblib`) |
| `feature_extractors.py` | `FeatureExtractor` (ABC), `ClassicalExtractor` (ABC) → `SiftExtractor`, `OrbExtractor`; `CnnExtractorBase` (ABC) → `AlexNetExtractor`, `ResNet101Extractor`; `FeatureExtractor.create` | Извлечение дескрипторов: OpenCV (SIFT, ORB) и PyTorch (AlexNet, ResNet-101) |
| `data_loader.py` | `DataLoader` (ABC), `LandmarksDataLoader`, `Sample` | Загрузка путей, классов и меток по split и источнику |
| `utils.py` | `to_system_path`, `read_image`, `is_image_file`, `list_image_files` | Длинные пути Windows, чтение BGR через `np.fromfile` + `cv2.imdecode` |
| `visualization.py` | `plot_histogram`, `visualize_image_with_histogram` | BoW-гистограмма и изображение с классом |
| `main.py` | `build_parser`, `setup_logging`, `_make_extractor_from_args`, `_make_extractor_from_model`, `run_train`, `run_test`, `run_predict`, `main` | CLI, режимы, логирование |

### Классы и функции

**`FeatureExtractor` (ABC)** — `detect_and_compute(image) -> descriptors (N, d)`; `get_params()`; `name()`; `create(name, **params)`; `available()`.

**`ClassicalExtractor` (ABC)** — `preprocess`: grayscale, resize по `max_side`; `max_side`, `nfeatures`.
- **`SiftExtractor`** — SIFT + опционально RootSIFT, `descriptor_size=128`.
- **`OrbExtractor`** — ORB, `unpackbits` в 256 `float32`, `descriptor_size=256`.

**`CnnExtractorBase` (ABC)** — `preprocess`: RGB, resize `input_size`, `/255`, ImageNet-нормализация, CHW, батч; `postprocess`: `(C,H,W) -> (H*W,C)`, L2; `eval()` и `no_grad()`; `layer`, `input_size`, `device`, `l2_normalize`.
- **`AlexNetExtractor`** — `AlexNet_Weights.IMAGENET1K_V1`, слой `features.11`.
- **`ResNet101Extractor`** — `ResNet101_Weights.IMAGENET1K_V2`, слой `layer3`.

**`BagOfWords`**:
- `build_vocabulary(descriptors_list)` — подвыборка `max_descriptors`, `MiniBatchKMeans(vocab_size)` → `vocabulary (K, d)`;
- `compute_histogram(descriptors)` — ближайший центроид, `np.bincount`, L1; при `N=0` — нулевой вектор;
- `compute_histograms(descriptors_list)` — матрица `(n_images, K)`;
- `train(histograms, labels)` — `RandomForestClassifier` / `SVC`;
- `predict(histogram)` — индекс класса;
- `predict_scores(histogram)` — вектор достоверностей (`predict_proba` или one-hot);
- `save_model(path)` / `load_model(path)` — `joblib`: `vocabulary`, `classifier`, `class_names`, `extractor_params`, `descriptor_size`, `vocab_size`, `classifier_type`, `random_state`.

**`extract_all(extractor, samples)`** — прогон экстрактора по `Sample`, список матриц дескрипторов, лог каждые 50 изображений.

**`LandmarksDataLoader`** — `class_names()`, `get_samples(split)`, `num_classes()`, опциональный `sources`.

**`utils`** — `read_image(path)` (BGR, кириллица, длинные пути), `is_image_file`, `list_image_files`, `to_system_path`.

**`visualization`** — `plot_histogram(hist, save_path, show)`, `visualize_image_with_histogram(image, hist, predicted_class, save_path, show)`.

**`main.py`** — `build_parser()` (три subparsers); `setup_logging(level, log_file)`; `_make_extractor_from_args` (`train`); `_make_extractor_from_model` (`test`/`predict`, восстановление того же экстрактора из `extractor_params`); `run_train` (данные → экстрактор → дескрипторы → словарь → гистограммы → классификатор → save); `run_test` (load → экстрактор → дескрипторы → гистограммы тем же словарём → `predict` → `Top-1 accuracy`); `run_predict` (load → экстрактор → дескрипторы → гистограмма → `predict_scores` → top-K → визуализация); `main` (парсинг, логирование, диспетчеризация, обработка ошибок).

## Результаты экспериментов

Обучение на `trainval` (1333 изображения), тестирование на `test` (2354 изображения), 29 классов. Точность top-1:

| Экстрактор | Слой / параметры | K | Классификатор | Top-1 accuracy |
|---|---|---:|---|---:|
| ORB | `nfeatures=1000`, `fast_threshold=10` | 300 | RandomForest | 0.2307 |
| SIFT (RootSIFT) | `nfeatures=1000`, `use_rootsift=True` | 300 | RandomForest | 0.4456 |
| AlexNet | `features.11`, input 224 | 300 | RandomForest | 0.5765 |
| ResNet-101 | `layer3`, input 224 | 300 | RandomForest | 0.7634 |
| **ResNet-101** | **`layer3`, input 224** | **1000** | **RandomForest** | **0.8139** |
| ResNet-101 | `layer3`, input 224 | 1000 | SVM (RBF) | 0.6453 |

Итоговая модель — `models/resnet101_rf_k1000.pkl` (ResNet-101 `layer3`, K=1000, RandomForest).

**Выводы:** качество растёт монотонно ORB < SIFT < AlexNet < ResNet-101; увеличение K с 300 до 1000 для ResNet-101 даёт +5.05 п.п.; SVM проигрывает RandomForest; основная ошибка — путаница визуально похожих классов (Нижегородский кремль → Московский кремль), так как BoW теряет пространственное расположение слов; CNN дают существенный прирост за счёт семантических признаков.
