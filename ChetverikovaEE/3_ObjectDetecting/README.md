# Практическая работа №3. Детектирование объектов на изображениях с использованием библиотеки OpenCV

Приложение для детектирования транспортных средств (класс **CAR**) на одиночных
изображениях, видеофайлах и последовательностях кадров средствами **DNN-модуля
библиотеки OpenCV** с использованием предобученных нейронных сетей в формате ONNX.

## Возможности

| Функция | Описание |
|---|---|
| 3 модели детектирования | SSD MobileNet v1, YOLOv4-tiny, RetinaNet (все ONNX, вывод на CPU) |
| Тестовый режим (`image`) | обработка одного изображения, вывод прямоугольников с классом и достоверностью |
| Тестовый режим (`video`) | обработка видеофайла или директории с кадрами |
| Валидационный режим (`validation`) | обработка размеченного набора с вычислением метрик **TPR** и **FDR** |
| Сохранение результатов | кадры с отрисованными прямоугольниками (директория) или видео (`.mp4`/`.avi`) |
| Журналирование | ход выполнения и результаты детектирования в консоль и/или файл журнала |

## Структура проекта

```
lab3_object_detection/
├── main.py                  # точка входа: разбор аргументов, проверка режима, запуск
├── cli_argument_parser.py   # парсер аргументов командной строки и валидация режима
├── image_utils.py           # read_image, класс Image, read_classnames
├── frame_reader.py          # FrameReader, VideoFrameReader, DirectoryFrameReader
├── frame_writer.py          # FrameWriter, DirectoryFrameWriter, VideoFrameWriter
├── model_wrapper.py         # ModelWrapper и три наследника (SSD / YOLOv4-tiny / RetinaNet)
├── visualization.py         # draw_rectangles - отрисовка прямоугольников и подписей
├── pipelines.py             # image_inference_pipeline, video_inference_pipeline
├── evaluation.py            # load_ground_truth, calculate_frame_stats, evaluate_dataset, calculate_metrics
├── requirements.txt
├── models/                  # веса ONNX, файлы классов, якоря SSD
└── results/                 # примеры результатов запуска (изображения, видео, метрики)
```

## Установка

```bat
:: Windows (CMD/PowerShell)
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск

### Тестовый режим: одно изображение

```bat
python main.py --mode image --model retinanet --image car_detection_dataset\imgs_MOV03478\000000.jpg
```

Результат - перечень окаймляющих прямоугольников с классом и достоверностью:

```
00:13:53 [INFO] Обнаружено объектов: 5
00:13:53 [INFO]   car: 0.935, box=(101, 211, 233, 307)
00:13:53 [INFO]   car: 0.889, box=(172, 98, 279, 180)
00:13:53 [INFO]   car: 0.873, box=(345, 84, 440, 164)
00:13:53 [INFO]   car: 0.846, box=(482, 2, 565, 39)
00:13:53 [INFO]   car: 0.750, box=(434, 389, 531, 478)
```

С сохранением изображения с отрисованными прямоугольниками:

```bat
python main.py --mode image --model yolov4_tiny --image car_detection_dataset\imgs_MOV03478\000000.jpg --save-dir results\out
python main.py --mode image --model retinanet --image car_detection_dataset\imgs_MOV03478\000000.jpg --save-dir results\out
```

### Тестовый режим: видео или директория с кадрами

```bat
python main.py --mode video --model retinanet --video car_detection_dataset\video.mp4 --save-video results\video.mp4 --max-frames 30
python main.py --mode video --model retinanet --dir car_detection_dataset\imgs_MOV03478 --save-dir results\frames_out --max-frames 20
```

### Валидационный режим: метрики TPR и FDR

```bat
:: по директории с кадрами
python main.py --mode validation --model retinanet ^
    --dir car_detection_dataset\imgs_MOV03478 ^
    --ground-truth car_detection_dataset\mov03478_bboxes.txt ^
    --metrics-file results\val_retinanet.json ^
    --save-dir results\validation_retinanet 
```

```bat
:: по директории с кадрами
python main.py --mode validation --model ssd_mobilenet ^
    --dir car_detection_dataset\imgs_MOV03478 ^
    --ground-truth car_detection_dataset\mov03478_bboxes.txt ^
    --metrics-file results\val_ssd_mobilenet.json ^
    --save-dir results\validation_ssd_mobilenet 
```

```bat
:: по директории с кадрами
python main.py --mode validation --model yolov4_tiny ^
    --dir car_detection_dataset\imgs_MOV03478 ^
    --ground-truth car_detection_dataset\mov03478_bboxes.txt ^
    --metrics-file results\val_yolov4_tiny.json ^
    --save-dir results\validation_yolov4_tiny
```

### Параметры командной строки

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--mode` | - (обязательный) | `image` / `video` / `validation` |
| `--model` | `ssd_mobilenet` | `ssd_mobilenet`, `yolov4_tiny`, `retinanet` |
| `--model-path` | путь в `models/` | файл весов ONNX |
| `--classnames` | путь в `models/` | файл имён классов модели |
| `--anchors` | путь в `models/` | якоря SSD (`.npy`) |
| `--image` | - | изображение (режим `image`) |
| `--video` | - | видеофайл (режимы `video`, `validation`) |
| `--dir` | - | директория с кадрами (режимы `video`, `validation`) |
| `--ground-truth` | - | файл разметки (режим `validation`) |
| `--target-class` | `car` | фильтр классов (список через запятую; пусто - без фильтра) |
| `--conf-threshold` | `0.5` | порог достоверности детекции |
| `--nms-threshold` | `0.4` | порог IoU подавления не-максимумов NMS|
| `--iou-threshold` | `0.5` | порог IoU сопоставления с разметкой (валидация) |
| `--batch-size` | `8` | размер пачки кадров, извлекаемых из источника |
| `--max-frames` | - | ограничение числа кадров (для отладки) |
| `--save-dir` | - | директория сохранения кадров с прямоугольниками |
| `--save-video` | - | сохранение результата в видеофайл |
| `--metrics-file` | - | сохранение метрик в JSON (режим `validation`) |
| `--log-file` | - | дублирование журнала в файл |
| `--show` | выкл. | показ результата в окне OpenCV |

## Формат данных

Разметка `mov03478_bboxes.txt` - по одной строке на объект:

```
<id кадра> <класс> <x1> <y1> <x2> <y2>
```

где `(x1, y1)` - левый верхний, `(x2, y2)` - правый нижний угол прямоугольника.
Номер кадра - индекс кадра в последовательности (с нуля): для директории это
позиция файла в естественноотсортированном списке (`frame_2.png` раньше
`frame_10.png`), для видео - индекс кадра в потоке OpenCV. В валидационном
режиме используются объекты класса **CAR** (строки `CAR`/`car`), классы
фильтруются без учёта регистра.

## Реализованные классы и функции

### cli_argument_parser.py

- `build_arg_parser()` - конструктор `argparse.ArgumentParser` с тремя группами
  аргументов (источники данных, результаты, параметры детектирования);
- `validate_arguments(args)` - **проверка режима запуска**: соответствие
  аргументов выбранному режиму (`image` требует `--image`; `video` - ровно один
  из `--video`/`--dir`; `validation` - источник + `--ground-truth`), проверка
  существования файлов, подстановка стандартных путей моделей;
- `parse_arguments(argv)` - разбор и валидация аргументов командной строки;
- константы `MODE_IMAGE`, `MODE_VIDEO`, `MODE_VALIDATION`.

### image_utils.py

- `read_image(path)` - чтение изображения из файла (BGR, `uint8`) с проверками;
- `Image` - класс предобработки изображения:
  - `resize(size, letterbox)` - приведение к входному размеру сети; в режиме
    letterbox пропорции сохраняются, поля заполняются цветом 114;
  - `normalize(scale, mean, swap_rb)` - нормализация `(x - mean) * scale`
    с перестановкой каналов BGR→RGB;
  - `to_4d_tensor()` - преобразование в четырёхмерный тензор `(1, C, H, W)`
    `float32`, обрабатываемый модулем DNN OpenCV;
  - `transform` - параметры последнего преобразования (масштаб, сдвиги
    letterbox) для обратного пересчёта координат прямоугольников;
- `read_classnames(path)` - чтение имён классов из файла; поддерживаются
  форматы `<id> <name>` (COCO-90) и `<name>` по строкам (COCO-80);
  возвращает объект `ClassNames` с двусторонним поиском имя↔номер.

### frame_reader.py

- `FrameReader` (абстрактный) - источник кадров: пачки
  `[(номер кадра, кадр BGR), ...]` методом `read_batch()`, поддержка
  итератора и контекстного менеджера;
- `VideoFrameReader(FrameReader)` - чтение из видеофайла
  (`cv2.VideoCapture`), хранит fps, размер кадра, число кадров;
- `DirectoryFrameReader(FrameReader)` - чтение из папки с изображениями
  (естественная сортировка имён);
- `create_frame_reader(source, batch_size)` и `FrameReader.create(...)` -
  фабрика выбора источника по типу пути (директория/файл).

### model_wrapper.py

- `Detection` - результат детекции: координаты в пикселях кадра, класс,
  достоверность; `clip()` - обрезка по границам кадра;
- `ModelWrapper` (абстрактный) - обёртка над ONNX-моделью:
  - `_load_model()` - **загрузка ONNX-модели** средствами `cv2.dnn.readNetFromONNX`;
  - `set_input(blob)` - **подготовка входных данных** (установка входного тензора);
  - `inference()` - **прямой проход** (нормализация результатов к списку тензоров);
  - `process_output()` - **постобработка**: декодирование предсказаний,
    преобразование координат в пиксели кадра, отбраковка вырожденных
    прямоугольников, подавление не-максимумов;
  - `detect(frame)` - полный цикл `preprocess → set_input → inference → process_output`;
  - `_apply_nms()` - подавление не-максимумов по классам (`cv2.dnn.NMSBoxes`);
  - `scale_boxes()` - преобразование координат (нормированные / пиксели входа /
    letterbox) к пикселям исходного кадра;
- наследники: `SSDMobileNetModel`, `YoloV4TinyModel`,
  `RetinaNetModel`;
- `create_model(args)` - фабрика моделей по аргументам командной строки
  (реестр `MODEL_REGISTRY`).

### visualization.py

- `draw_rectangles(image, detections, ...)` - отрисовка прямоугольников,
  подписей и фона подписей на одном изображении; подпись вида
  `car 0.87` содержит класс транспортного средства и достоверность, выданную
  моделью; цвет определяется классом объекта.

### frame_writer.py

- `FrameWriter` (абстрактный) - запись результата: `write()`, пакетные методы
  `write_batch()` и `write_all()`, освобождение ресурсов `release()`,
  контекстный менеджер;
- `DirectoryFrameWriter(FrameWriter)` - сохранение кадров как отдельных
  изображений (`frame_000000.png`, ...);
- `VideoFrameWriter(FrameWriter)` - запись в видеофайл (`cv2.VideoWriter`,
  fourcc выбирается по расширению);
- `create_frame_writer(destination, fps, frame_size)` и
  `FrameWriter.create(...)` - **фабричные методы** автоматического выбора
  класса по расширению/типу пути.

### pipelines.py

- `image_inference_pipeline(model, image, logger)` - обработка одного
  изображения: инференс, получение окаймляющих прямоугольников, журналирование;
- `video_inference_pipeline(model, reader, writer, ...)` - обработка видео
  или набора кадров: последовательный инференс для каждого кадра из пачек
  `FrameReader`, опциональная запись визуальных результатов; возвращает
  `{номер кадра: [Detection, ...]}`.

### evaluation.py

- `load_ground_truth(path)` - чтение разметки из текстового файла в словарь
  `{id кадра: [GroundTruthBox]}` с журналированием пропущенных строк;
- `iou(box_a, box_b)` - метрика пересечения по объединению;
- `calculate_frame_stats(ground_truth_boxes, detections, iou_threshold)` -
  подсчёт TP, FP, FN для одного кадра по метрике IoU (жадное сопоставление
  детекций по убыванию достоверности);
- `evaluate_dataset(model, reader, ground_truth, ...)` - агрегация статистики
  по всему набору данных (`DatasetStats`);
- `calculate_metrics(stats)` - итоговые метрики: `TPR = TP / (TP + FN)`,
  `FDR = FP / (TP + FP)`.

### main.py

- `setup_logging()` - журнал в консоль и (опционально) в файл;
- `run_image_mode()` / `run_video_mode()` / `run_validation_mode()` -
  реализация трёх режимов;
- `main(argv)` - интеграция всех компонентов с обработкой ошибок
  (отсутствие файлов, недоступные источники, ошибки декодирования) и
  журналированием хода выполнения; возвращает код завершения.

## Мини-отчёт: препроцессинг и постобработка моделей

Все три модели загружаются через `cv2.dnn.readNetFromONNX` и исполняются на CPU
(`DNN_BACKEND_OPENCV`, `DNN_TARGET_CPU`). Вход сети формируется классом `Image`
(ресайз → нормализация → тензор `(1, C, H, W)`), выход декодируется в
`process_output()` соответствующего наследника; NMS выполняется с помощью 
`cv2.dnn.NMSBoxes` (пороги `--conf-threshold`, `--nms-threshold`).

### 1. SSD MobileNet v1 (`models/ssd_mobilenet_v1_pre_nms.onnx`)

- **Источник**: ONNX Model Zoo (`onnxmodelzoo/ssd_mobilenet_v1_10`,
  конвертация TensorFlow → ONNX, обучение на COCO, карта классов COCO-90).
- **Особенность подготовки.** Модель `ssd_mobilenet_v1_pre_nms.onnx` возвращает
  «сырые» результаты до NMS (два выхода — кодировки боксов и оценки классов) 
  и имеет чистый вход [1,3,300,300]. NMS-подграф в неё не включён, так как 
  импортёр ONNX модуля DNN OpenCV не может исполнить циклы Loop/If и BOOL-константы. 
  Декодирование боксов выполняется в коде относительно якорей из `ssd_mobilenet_anchors.npy`, 
  затем применяется NMS.
- **Препроцессинг**: прямой ресайз до 300×300; нормализация
  `(x - 127.5) / 127.5` (значения в диапазоне `[-1; 1]`); каналы BGR → RGB.
- **Выход сети**: `convert_scores` `[1, 1917, 91]` - оценки классов после
  сигмоиды (столбец 0 - фон, столбец k - класс k карты COCO-90) и `concat`
  `[1, 1917, 1, 4]` - кодировки боксов `(dy, dx, log dh, log dw)`
  относительно 1917 якорей.
- **Постобработка**: декодирование боксов по формуле TF FasterRcnnBoxCoder:
  `ycenter = dy·0.1·h_anchors + ycenter_anchors`, `w = exp(dw·0.2)·w_anchors`
  (проверено на совпадение с графовым декодером: расхождение 0.0);
  класс = `argmax` по столбцам 1..90, достоверность - его значение;
  координаты нормированы к `[0..1]` → умножение на размеры кадра;
  порог достоверности, NMS. Класс `car` соответствует столбцу 3.

### 2. YOLOv4-tiny (`models/yolov4-tiny.onnx`)

- **Источник**: конверсия Darknet → ONNX (репозиторий Kalray), обучение на
  COCO, список классов COCO-80.
- **Препроцессинг**: прямой ресайз до 416×416; нормализация `x / 255`;
  каналы BGR → RGB (эмпирически проверено: RGB даёт лучшие оценки, чем BGR).
- **Выход сети**: две сырые головы Darknet `[1, 255, 13, 13]` и
  `[1, 255, 26, 26]`; 255 = 3 якоря × 85 значений
  `(tx, ty, tw, th, objectness, 80 оценок классов)` - без сигмоидов.
- **Постобработка**: декодер Darknet: `bx = (sigmoid(tx) + cell_x) / S`,
  `bw = exp(tw) · anchor_w / 416`; сигмоиды для objectness и оценок классов;
  достоверность = `objectness × score(класс)`; якоря 13×13:
  `(81,82), (135,169), (344,319)`, якоря 26×26: `(10,14), (23,27), (37,58)`;
  координаты в пикселях входа 416 → умножение на `W/416`, `H/416`; порог, NMS.
  Класс `car` - индекс 2 списка COCO-80.

### 3. RetinaNet (`models/retinanet-9.onnx`)

- **Источник**: ONNX Model Zoo (`retinanet-9`), конверсия PyTorch-модели
  NVIDIA retinanet-examples; ResNet50-FPN, обучение на COCO, список классов
  COCO-80 (файл `coco80.txt`, класс `car` - индекс 2).
- **Препроцессинг**: прямой ресайз до 640×480; ImageNet-нормализация
  `(x / 255 - mean) / std`, где `mean = (0.485, 0.456, 0.406)`,
  `std = (0.229, 0.224, 0.225)` (параметры из документации Model Zoo);
  каналы BGR → RGB. Нормализация поканальная - класс `Image.normalize`
  допускает векторный `scale`.
- **Выход сети**: 10 тензоров - 5 голов классификации `[1, 720, H, W]`
  (9 якорей × 80 классов; сигмоида уже применена внутри графа) и 5 голов
  регрессии `[1, 36, H, W]` (9 якорей × 4 дельты) для уровней пирамиды
  P3..P7 (шаги 8, 16, 32, 64, 128; всего 57600 якорей). Каналы упорядочены
  по якорям: `канал = якорь·80 + класс` и `канал = якорь·4 + координата`.
- **Постобработка**: генерация якорей по схеме исходной модели
  (ratios 1 : 2 : 0.5, масштабы 4·2^(i/3), центр якоря в центре ячейки;
  всего 9 якорей на ячейку) и декодирование дельт по формуле delta2box из
  retinanet-examples: `центр = дельта·размер_якоря + центр_якоря`,
  `размер = exp(дельта)·размер_якоря` (конвенция "+1" в размерах, обрезка
  по границам входа); координаты в пикселях входа 640×480 → умножение на
  `W/640`, `H/480`; порог достоверности, NMS.


## Метрики качества

Сопоставление детекций с разметкой выполняется по кадрам: детекции
сортируются по убыванию достоверности, каждой назначается незанятый объект
разметки с максимальным IoU ≥ `--iou-threshold` (по умолчанию 0.5).

```
TPR = TP / (TP + FN)   - доля правильно обнаруженных объектов разметки (полнота);
FDR = FP / (TP + FP)   - доля ложных срабатываний среди всех детекций.
```

## Лучшие результаты на тестовых данных

| Параметр | Значение | Описание| 
|---|---|---|
| `--model` |`RetinaNet` | модель детектора |
| `--conf-threshold` | `0.5` | порог достоверности детекции |
| `--nms-threshold` | `0.4` | порог IoU подавления не-максимумов NMS|
| `--iou-threshold` | `0.5` | порог IoU сопоставления с разметкой (валидация) |

**TPR = 0.8492**

**FDR = 0.0421**