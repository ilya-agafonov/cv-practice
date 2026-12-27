# Практическая работа №2. Классификация архитектурных объектов

Приложение классифицирует фотографии достопримечательностей методом Bag of Visual Words. В нём можно сравнить два классических дескриптора OpenCV и три способа извлечения признаков предобученными моделями PyTorch.

## Данные

[Официальный набор данных курса](https://cloud.unn.ru/s/MPfwfnbB6HaSXLC) содержит обучающую часть `trainval` и тестовую `test`. Загрузчик принимает папку с этими каталогами или общую обёртку над ней. Поддерживается структура `split/source/class/image` для источников NNSUDataset и ExtDataset, а также `split/class/image`. Меткой служит имя папки класса. Точные побайтовые копии тестовых снимков исключаются из обучения. Для полного прогона используется вся оставшаяся обучающая часть и весь тестовый набор.

## Извлечение признаков

| Метод | Подготовка | Выход |
|---|---|---|
| SIFT | Коррекция EXIF, уменьшение до 640 px по длинной стороне, перевод в серый | До 400 локальных 128-мерных дескрипторов, нормированных по L2 |
| ORB | Та же подготовка | До 400 локальных 256-битовых дескрипторов. Биты распаковываются в 256 чисел 0 или 1, чтобы использовать евклидову метрику в K-средних. Для двух бинарных векторов квадрат этой метрики равен расстоянию Хэмминга |
| ResNet-18 | RGB, веса ImageNet V1. Короткая сторона приводится к 256 px с билинейной интерполяцией, из центра берётся 224×224, затем применяется нормализация ImageNet | Последняя карта свёрточных признаков (`layer4`), 49 локальных 512-мерных векторов с L2-нормировкой |
| MobileNetV3-Small | RGB и те же операции с официальными весами ImageNet V1 модели | Выход блока `features`, 49 локальных 576-мерных векторов с L2-нормировкой |
| DINOv2 ViT-S/14 | RGB, короткая сторона 256 px с бикубической интерполяцией, центральный кроп 224×224, нормализация ImageNet | 256 локальных векторов по 384 числа из последнего слоя ViT с L2-нормировкой. Глобальный CLS-токен исключается |

Нормализация ImageNet применяет средние RGB (0.485, 0.456, 0.406) и стандартные отклонения (0.229, 0.224, 0.225) к значениям в диапазоне [0, 1]. Сети работают пакетами в режиме инференса. Для каждой позиции карты H×W берётся вектор из C каналов до pooling и полносвязной головы. DINOv2 разбивает вход на патчи 14×14 пикселей и возвращает по дескриптору на каждый патч. При первом запуске PyTorch Hub скачивает официальный код DINOv2.

## Словарь и классификация

1. Для каждого метода отдельно строится словарь из 128 центров методом MiniBatchKMeans. Для подгонки словаря случайно выбирается до 1 000 обучающих фото и до 48 дескрипторов с каждого. Все обучающие фото участвуют в построении гистограмм и обучении классификатора.
2. Каждый дескриптор относится к ближайшему центру. По количеству попаданий строится гистограмма. Ненулевые гистограммы делятся на сумму, после чего из каждого значения извлекается квадратный корень. При отсутствии дескрипторов используется нулевой вектор.
3. Линейный SVM обучается на гистограммах. Веса классов компенсируют дисбаланс. Вместе с моделью сохраняется словарь.
4. На тесте используются сохранённые центры и классификатор. Выводятся accuracy и macro-F1. Вторая метрика усредняет F1 по классам.

## Запуск

Требуется Python 3.10 или новее. Для GPU установите совместимые сборки PyTorch и torchvision. Colab обычно уже содержит необходимые пакеты.

```bash
python -m pip install -r requirements.txt
python run.py train --data dataset --method resnet18 --model runs/resnet18.joblib --device auto
python run.py test --data dataset --model runs/resnet18.joblib --report runs/resnet18.json --predictions runs/resnet18.csv
python run.py predict --image photo.jpg --model runs/resnet18.joblib --histogram runs/example.png
```

В `train` доступны `sift`, `orb`, `resnet18`, `mobilenet_v3_small` и `dinov2_vits14`. `--device cuda` требует CUDA для нейросетевых режимов. OpenCV и классификатор scikit-learn работают на CPU. `--limit-per-class` предназначен для пробного запуска. Значение по умолчанию 0 использует полную выборку. Загружайте только свои файлы моделей joblib или модели из доверенного источника.

## Запуск DINOv2

После установки зависимостей скачайте предобученные веса в папку лабораторной.

```bash
python download_dinov2_weights.py
```

Скрипт сохраняет веса в `weights/dinov2_vits14_pretrain.pth` и проверяет SHA-256. Если проверенный файл уже есть в кэше PyTorch, скрипт берёт его оттуда. `train`, `test` и `predict` автоматически используют локальный чекпоинт. Если файла нет, веса загружает PyTorch Hub. Для `test` и `predict` также нужен обученный классификатор `.joblib`.

```bash
python run.py train --data dataset --method dinov2_vits14 --model runs/dinov2_vits14.joblib --device auto
python run.py test --data dataset --model runs/dinov2_vits14.joblib --report runs/dinov2_vits14.json
```

### Проверка на тестовых фото

Из папки `2_ImageClassification` запустите `predict` с классификатором DINOv2 из `models/` и двумя фото из официальной тестовой выборки.

```bash
python run.py predict --device cpu --model models/dinov2_vits14.joblib \
    --image examples/11_SpasskyOldFairCathedral/00895_20231126_1108575.jpg \
    --histogram examples/11_SpasskyOldFairCathedral/00895_20231126_1108575_hist.jpg
# 11_SpasskyOldFairCathedral

python run.py predict --device cpu --model models/dinov2_vits14.joblib \
  --image examples/05_PecherskyAscensionMonastery/20251127_103707.jpg
# 05_PecherskyAscensionMonastery
```

## Результаты на официальной выборке

На CPU сравнивались последние и промежуточные слои на 2 354 тестовых изображениях из 29 классов. Для каждого слоя словарь из 128 визуальных слов и линейный SVM обучались на 1 330 изображениях. Веса нейросетей были фиксированными.

| Метод | Слой | Accuracy на CPU | Macro-F1 на CPU |
|---|---|---:|---:|
| DINOv2 ViT-S/14 | Последний блок | 87,77% | 87,52% |
| DINOv2 ViT-S/14 | `blocks.8` | 48,64% | 47,84% |
| ResNet-18 | `layer4` | 63,98% | 63,50% |
| ResNet-18 | `layer3` | 65,68% | 63,90% |
| MobileNetV3-Small | `features` | 58,79% | 59,22% |
| MobileNetV3-Small | `features.8` | 56,41% | 54,74% |

[Ноутбук Colab с прогоном DINOv2](https://colab.research.google.com/drive/1HEjR3G5RGx59rQMZqZCi8MDiKnUdaF7h#scrollTo=Yykk_xA3xU8X)

## Выбор слоя нейросети

Флаг `--layer` в режиме `train` задаёт имя узла графа Torchvision. Например, у ResNet‑18 можно взять `layer3`, `layer4` или `layer3.0.conv2`, у MobileNetV3‑Small — `features.8`. `create_feature_extractor` возвращает значение выбранного узла. Если указать имя целого блока, используется последний узел внутри этого блока. Без флага берутся `layer4` для ResNet‑18 и `features` для MobileNetV3‑Small.

У DINOv2 `--layer blocks.8` выбирает патч-токены после девятого блока. Индексы идут от 0 до 11. Без флага используются патч-токены последнего блока.

```bash
python run.py train --data dataset --method resnet18 --layer layer3 --model models/resnet18_layer3.joblib --device cpu --batch-size 4
python run.py test --data dataset --model models/resnet18_layer3.joblib --device cpu
python run.py predict --model models/resnet18_layer3.joblib --image photo.jpg --device cpu --histogram runs/example.png
```

```bash
python run.py train --data dataset --method dinov2_vits14 --layer blocks.8 --model models/dinov2_vits14_blocks8.joblib --device cpu --batch-size 8
python run.py test --data dataset --model models/dinov2_vits14_blocks8.joblib --device cpu --batch-size 8
```

Имя узла сохраняется вместе со словарём и классификатором. `test` и `predict` читают его из файла модели. Для перехода на другой слой обучите новый словарь и классификатор. Для проверки на небольшой выборке укажите `--limit-per-class 2` в командах обучения и теста.

Чтобы вывести имена узлов ResNet‑18, запустите команду ниже. Для MobileNetV3‑Small замените `resnet18` на `mobilenet_v3_small`.

```bash
python -c "from torchvision.models import resnet18; from torchvision.models.feature_extraction import get_graph_node_names; print(*get_graph_node_names(resnet18())[1], sep=chr(10))"
```

Выбранный узел должен выдавать тензор признаков. Карта `[B, C, H, W]` даёт `H × W` дескрипторов на фото, а тензор `[B, C]` — один. Например, `layer3` ResNet‑18 при входе 224 × 224 даёт 196 дескрипторов по 256 чисел. Для DINOv2 используются его патч-токены, для SIFT и ORB — локальные признаки OpenCV.
