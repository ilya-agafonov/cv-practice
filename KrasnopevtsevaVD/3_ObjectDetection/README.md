# Лабораторная работа №3. Детектирование автомобилей

Приложение на Python для детектирования объектов класса **CAR** на кадрах
дорожного движения с использованием **OpenCV DNN** (модуль `cv2.dnn`).
Поддерживаются три предобученные модели: **YOLOv5s**, **YOLOv5n**, **YOLOv8n**.

## Цель работы

Разработать приложение для детектирования объектов на изображениях и кадрах
видеопотока с использованием обученной нейронной сети, реализовать
препроцессинг и постпроцессинг для выбранных моделей, а также оценить
качество детектирования по метрикам **TPR** и **FDR**.

## Набор данных

Последовательность кадров дорожного движения (`imgs_MOV03478`, 3456 кадров,
640×480) и разметка `mov03478_bboxes.txt`. Формат строки разметки:

```
<id кадра> <класс> <x1> <y1> <x2> <y2>
```

Классы: `CAR`, `BUS`. В работе оценивается только `CAR` (19 324 рамки).

## Структура проекта

```
3_ObjectDetection/
├── main.py            # CLI, пайплайны, отрисовка, точка входа
├── frames.py          # чтение/запись кадров (папка / видео)
├── detectors.py       # Image, ModelWrapper, YoloV5Wrapper
├── evaluation.py      # IoU, сопоставление, TPR/FDR
├── check_env.py       # проверка окружения и моделей
├── coco.names         # 80 классов COCO (car = индекс 2)
├── requirements.txt
├── models/
│   ├── yolov5s.onnx
│   ├── yolov5n.onnx
│   └── yolov8n.onnx
└── car_detection_dataset/
    ├── imgs_MOV03478/
    └── mov03478_bboxes.txt
```

## Установка

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

`requirements.txt`:
```
opencv-python==4.10.0.84
numpy==1.26.4
```

## Запуск

### Тестовый режим — одно изображение

```bash
python main.py image --input "car_detection_dataset\imgs_MOV03478\000000.jpg" --model yolov5s --output results --show
```

В консоли — список найденных CAR с координатами и уверенностью,
в `results/` — изображение с отрисованными рамками.

### Тестовый режим — видео или папка с кадрами

```bash
# папка - видео
python main.py video --input "car_detection_dataset\imgs_MOV03478" --model yolov5s --step 32 --output "results\traffic.avi"

# видео - папка с изображениями
python main.py video --input "results\dataset.avi" --model yolov5s --output "results\video_frames"

# видео - видео
python main.py video --input "results\dataset.avi" --model yolov5s --output "results\traffic.avi"

# только вывод в консоль, без сохранения
python main.py video --input "car_detection_dataset\imgs_MOV03478" --model yolov5n --step 32
```

### Валидация — метрики TPR/FDR

```bash
python main.py validate --input "car_detection_dataset\imgs_MOV03478" ^
    --annotations "car_detection_dataset\mov03478_bboxes.txt" ^
    --model yolov5s --log results\val_yolov5s.txt
```

В консоли — JSON с `frames`, `tp`, `fp`, `fn`, `tpr`, `fdr`.
С `--output results\validation` дополнительно сохраняются кадры с предсказаниями.
С `--log` метрики дублируются в UTF-8 файл.

### Параметры CLI

| Параметр | Назначение | По умолчанию |
|---|---|---|
| `--model` | выбор модели: `yolov5s`, `yolov5n`, `yolov8n` | `yolov5s` |
| `--input` | изображение / видео / папка с кадрами | — |
| `--output` | куда сохранить результат | не сохраняется |
| `--annotations` | файл разметки (для `validate`) | — |
| `--confidence` | нижний порог уверенности | 0.25 |
| `--nms` | порог NMS | 0.45 |
| `--iou` | порог IoU при оценке | 0.50 |
| `--step` | интервал отбора кадров | 1 |
| `--show` | показать окно с результатом | выкл. |
| `--log` | файл лога (UTF-8) | не пишется |

## Описание модулей

### `frames.py`

- `read_image(path)` — чтение изображения с поддержкой кириллицы в пути
  (`np.fromfile` + `cv2.imdecode`).
- `FrameReader` — абстрактный читатель; фабрика `FrameReader.create(path, step)`
  выбирает `DirectoryFrameReader` или `VideoFrameReader`.
- `DirectoryFrameReader` — читает кадры из папки, `frame_id` берётся из имени файла.
- `VideoFrameReader` — читает кадры из видео с шагом `step`.
- `FrameWriter` — абстрактный писатель; `FrameWriter.create(output, fps, size)`
  выбирает `DirectoryFrameWriter` (JPEG в папку) или `VideoFrameWriter` (AVI/MJPG, MP4/mp4v).
- Методы `write`, `write_batch`, `write_all`, `release`.

### `detectors.py`

- `read_classnames(path)` — загрузка списка классов из `.names`.
- `Image` — хранит исходный кадр и метаданные масштабирования; `to_blob()`
  готовит NCHW-тензор, `boxes_to_orig()` переводит координаты обратно.
- `Detection` — dataclass результата: `x1, y1, x2, y2, score, class_id, class_name`.
- `ModelWrapper` — абстрактная обёртка: `set_input`, `inference`, `process_output`,
  а также `apply_nms` (через `cv2.dnn.NMSBoxes`) и `detect` (полный цикл).
- `YoloV5Wrapper` — декодер для YOLOv5u и YOLOv8n (у них одинаковый выход
  `[1, 84, 8400]`): транспонирование, фильтр по CAR, `cxcywh→xyxy`, пересчёт
  координат, NMS.

### `evaluation.py`

- `load_ground_truth(path, target_class="CAR")` — читает разметку, оставляет CAR.
- `iou(box_a, box_b)` — IoU двух прямоугольников xyxy.
- `calculate_frame_stats(preds, gt_boxes, iou_threshold)` — сопоставление
  предсказаний с эталонами (TP/FP/FN для кадра).
- `evaluate_dataset(pairs, gt, iou_threshold)` — агрегация по набору.
- `calculate_metrics(stats)` — TPR = TP/(TP+FN), FDR = FP/(TP+FP).

### `main.py`

- `cli_argument_parser()` — разбор аргументов.
- `draw_rectangles(image, detections)` — отрисовка рамок, подписей и фона.
- `image_inference_pipeline`, `video_inference_pipeline`, `validate_pipeline`.
- `main()` — выбор режима, логирование, обработка ошибок.

---

## Как работают используемые модели

### YOLOv5s и YOLOv5n

**Архитектура.** Однокаскадный детектор (one-stage). Вход 640×640 подаётся в
свёрточную магистраль (CSPDarknet), затем в PANet-голову, которая формирует
три карты признаков со stride 8, 16, 32. Голова **anchor-free**: для каждой
точки сетки предсказываются 4 координаты рамки и 80 оценок классов COCO.

**Почему выход `[1, 84, 8400]`.** Три карты признаков при 640×640 дают
80×80 + 40×40 + 20×20 = 6400 + 1600 + 400 = **8400** позиций. На каждой —
84 числа: 4 (`cx, cy, w, h`) + 80 классов. Отдельного objectness нет:
уверенность объекта = оценка класса.

**Препроцессинг.** Пропорциональное масштабирование до 640×640 с паддингом
по центру (серый 114), BGR→RGB, деление на 255, NCHW (`cv2.dnn.blobFromImage`).
Фактический масштаб и паддинг запоминаются для обратного пересчёта.

**Постпроцессинг.** Выход транспонируется в `[8400, 84]`. Уверенность CAR =
оценка класса с индексом 2 (`coco.names`). Отбираются кандидаты выше порога,
`cx,cy,w,h → x1,y1,x2,y2`, координаты пересчитываются в исходный кадр
(убирается паддинг, делится на масштаб), клипуются по границам. NMS
(`cv2.dnn.NMSBoxes`, порог 0.45).

**Разница s и n.** YOLOv5n — «nano»-версия: меньше каналов и блоков в
магистрали. Поэтому она в ~2 раза быстрее, но чуть менее точна.

### YOLOv8n

**Архитектура.** Следующее поколение YOLO. Отличия от v5:
- **Backbone** — C2f-блоки (Cross Stage Partial с двумя свёртками) вместо C3;
- **Head** — decoupled head: отдельные ветки для классификации и регрессии рамки;
- **Обучение** — TaskAlignedAssigner (более умное сопоставление предсказаний
  с эталонами) и DFL для регрессии рамок;
- **Anchor-free** — изначально спроектирована без якорей.

**Выход.** `[1, 84, 8400]` — **точно такой же формат**, как у YOLOv5u
(4 bbox + 80 классов, без objectness, каналы первые). Поэтому используется
тот же декодер `YoloV5Wrapper` без изменений.

**Препроцессинг/постпроцессинг.** Идентичны YOLOv5u: resize+паддинг до
640×640, RGB, /255, NCHW; транспонирование, фильтр по CAR (индекс 2),
`cxcywh→xyxy`, обратный пересчёт, NMS.



## Результаты

Полный набор: 3456 кадров, 19 324 эталонных CAR. Пороги: NMS 0.45, IoU 0.50.

### Порог уверенности 0.25

| Модель | TP | FP | FN | TPR | FDR | Время |
|---|---|---|---|---|---|---|
| YOLOv5s | 18 680 | 4 464 | 644 | **96.67%** | 19.29% | 218.9 с |
| YOLOv5n | 18 332 | 3 758 | 992 | 94.87% | **17.01%** | 99.6 с |
| YOLOv8n | 18 203 | 3 799 | 1 121 | 94.20% | 17.27% | 104.8 с |

### Порог уверенности 0.50

| Модель | TP | FP | FN | TPR | FDR | Время |
|---|---|---|---|---|---|---|
| YOLOv5s | 17 605 | 2 715 | 1 719 | **91.10%** | 13.36% | 241.3 с |
| YOLOv5n | 16 898 | 2 162 | 2 426 | 87.45% | 11.34% | 101.6 с |
| YOLOv8n | 16 523 | 1 943 | 2 801 | 85.51% | **10.52%** | 105.1 с |

### Влияние порога уверенности

При повышении порога с 0.25 до 0.50:
- **TPR снижается** (пропускаем менее уверенные объекты) — например, у YOLOv5s
  с 96.67% до 91.10%;
- **FDR тоже снижается** (меньше ложных срабатываний) — у YOLOv5s с 19.29%
  до 13.36%, у YOLOv8n с 17.27% до 10.52%.

Это классический компромисс precision/recall: высокий порог даёт меньше ложных,
но и меньше найденных объектов. Низкий порог — наоборот.

**Выводы.**
- **YOLOv5s** — максимальный TPR на обоих порогах (96.67% / 91.10%), но самый
  высокий FDR и самое долгое время.
- **YOLOv5n** — лучший баланс на 0.25: TPR 94.87% при минимальном FDR 17.01%
  и в 2.2 раза быстрее v5s.
- **YOLOv8n** — на 0.25 почти как v5n (TPR 94.20%, FDR 17.27%); на 0.50 даёт
  минимальный FDR (10.52%), но и минимальный TPR (85.51%).
- При повышении порога с 0.25 до 0.50 у всех моделей TPR падает, FDR тоже
  падает — классический компромисс precision/recall.

TPR = TP / (TP + FN) — доля найденных автомобилей среди всех размеченных.
FDR = FP / (TP + FP) — доля ложных срабатываний среди всех предсказаний CAR.