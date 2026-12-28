# Практическая работа №3. Детектирование объектов с использованием OpenCV DNN

Цель работы - детектировать автомобили (класс `CAR`) на изображениях, видео и последовательностях
кадров с помощью обученных ONNX-моделей и модуля `cv2.dnn`, а также вычислять метрики качества
TPR и FDR по разметке. Используются три модели: **YOLOv5s**, **YOLOX-Tiny** и **YOLO11s**.

## Результаты валидации

Полная последовательность MOV03478: 3456 кадров, 19 324 объекта `CAR`, пороги
`--confidence 0.25`, `--nms 0.45`, `--iou 0.5`:

| Модель | TP | FP | FN | TPR | FDR |
|---|---:|---:|---:|---:|---:|
| YOLOv5s | 17 483 | 4 099 | 1 841 | 0.9047 (90,47 %) | 0.1899 (18,99 %) |
| YOLOX-Tiny | 18 799 | 4 092 | 525 | 0.9728 (97,28 %) | **0.1788 (17,88 %)** |
| YOLO11s | **18 882** | 5 610 | 442 | **0.9771 (97,71 %)** | 0.2291 (22,91 %) |


## Запуск

Одно изображение:

```bash
python main.py image --input "car_detection_dataset\imgs_MOV03478\000000.jpg" --model yolov5s --output "outputs\000000_detected.jpg"
```

Папка кадров - видео:

```bash
python main.py video --input "car_detection_dataset\imgs_MOV03478" --model yolov5s --output "outputs\traffic.avi"
```

Видео - папка с размеченными кадрами:

```bash
python main.py video --input "outputs\traffic.avi" --model yolov5s --output "outputs\video_frames"
```

Валидация (первые 100 кадров; без `--max-frames` обрабатывается вся последовательность):

```bash
python main.py validate --input "car_detection_dataset\imgs_MOV03478" --annotations "car_detection_dataset\mov03478_bboxes.txt" --model yolov5s --max-frames 100
```

Основные опции: `--model {yolov5s,yolox_tiny,yolo11s}` (по умолчанию `yolo11s`), `--weights`,
`--classes`, `--confidence` (0.25), `--nms` (0.45), `--output`, `--batch-size` (8), `--start` (0),
`--max-frames`, `--iou` (0.5, только для `validate`). `--batch-size` задаёт размер пачки при чтении
и записи кадров; инференс всегда идёт последовательно по одному кадру.

Результаты выводятся в консоль и, если указан `--output`, сохраняются:

- в режиме `image` путь с расширением изображения сохраняет файл, иначе создаётся директория
  и результат кладётся туда под исходным именем;
- в режимах `video` и `validate` путь с расширением видео (`.mp4`, `.avi`, `.mov`, `.mkv`)
  даёт видеофайл, иначе создаётся директория с кадрами `%06d.jpg`.

Долгую обработку можно прервать `Ctrl+C`. Обработанные кадры записываются на диск пачками по
`--batch-size` по мере работы; при прерывании накопленная пачка дописывается, видеофайл
закрывается, и в `--output` остаётся всё, что успело обработаться (код возврата 130).

## Набор данных

`car_detection_dataset/`:

- `imgs_MOV03478/` - 3456 кадров `000000.jpg` … `003455.jpg` размером 640×480;
- `mov03478_bboxes.txt` - разметка `<id> <класс> <x1> <y1> <x2> <y2>`.

Всего 20 292 рамки: 19 324 `CAR` и 968 `BUS`. Обрабатывается только `CAR`, класс `BUS` полностью
игнорируется. На 3408 кадрах есть `CAR`, на 48 кадрах его нет - эти кадры остаются в валидации,
любая детекция на них считается FP.

Модели предобучены на COCO и не обязаны различать `CAR` и `BUS` идеально: если модель ошибочно
отнесла автобус к классу `CAR`, такая рамка считается ложным срабатыванием (FP) и входит в FDR.

## Окружение и модели

Окружение создаётся через Anaconda/Miniconda из `environment.yml`:

```bash
conda env create -f environment.yml
conda activate cv_lab3
```

Веса скачиваются в `models/` (файлы `models/*.onnx` добавлены в `.gitignore`):

| Модель | Файл | Источник | SHA-256 |
|---|---|---|---|
| YOLOv5s | `yolov5s.onnx` | [Ultralytics YOLOv5 v7.0](https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.onnx) | `8bc25a47abdbe2fd23e30eb948746bf856b031ea3cc815166687f52db9f8c659` |
| YOLOX-Tiny | `yolox_tiny.onnx` | [Megvii YOLOX 0.1.1rc0](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx) | `427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7` |
| YOLO11s | `yolo11s.onnx` | [Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.onnx) | `21d6650c5097610c92c76ce5e4b717976059169eaea4962035b90c6a92c07a8f` |

Также нужен `models/coco.names` - стандартный список 80 классов COCO (например,
[отсюда](https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names), SHA-256
`4d4aaea7bee6be2f675d9b53a9195ca36dfe6429f7479f29155da522a6c85930`).

```bash
curl -L -o models/yolov5s.onnx https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.onnx
curl -L -o models/yolox_tiny.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx
curl -L -o models/yolo11s.onnx https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.onnx
```

## Структура

```text
3_ObjectDetection/
├── main.py              # CLI, режимы работы, логирование и ошибки
├── frames.py            # FrameReader/FrameWriter и их наследники
├── image_utils.py       # read_image, read_classnames, Image, Detection
├── models.py            # ModelWrapper, YOLOv5, YOLOX, YOLO11, MODELS
├── pipelines.py         # image_inference_pipeline, video_inference_pipeline
├── metrics.py           # разметка, IoU, TP/FP/FN, TPR/FDR
├── visualization.py     # draw_rectangles
├── environment.yml      # окружение cv_lab3
├── README.md
├── models/              # coco.names и ONNX-веса (веса в .gitignore)
└── car_detection_dataset/
```

## Модели: препроцессинг и постпроцессинг

Для всех моделей берётся оценка класса `car` (индекс 2 в `coco.names`), отбрасываются
предсказания, у которых лучший класс не `car`, затем применяются порог `--confidence`,
обратный пересчёт координат в исходный кадр и `cv2.dnn.NMSBoxes` с порогом `--nms`.

**YOLOv5s** - вход `1×3×640×640`: letterbox с центрированием и заливкой 114, BGR→RGB, `/255`.
Выход `[1, 25200, 85]` (в OpenCV 5.1 приходит `float16`, приводится к `float32`): `cx, cy, w, h`,
objectness и 80 классов; оценка `car = objectness × p(car)`.

**YOLOX-Tiny** - вход `1×3×416×416`: пропорциональное изменение размера с прижатием к левому
верхнему углу и заливкой 114, BGR без нормализации (0…255). Выход `[1, 3549, 85]`: 52² + 26² + 13²
кандидатов для stride 8, 16, 32. Проверка показала, что в ONNX координаты не декодированы,
поэтому выполняется ручное декодирование:
`cx = (tx + grid_x) × stride`, `cy = (ty + grid_y) × stride`, `w = exp(tw) × stride`,
`h = exp(th) × stride`. Оценка `car = objectness × p(car)`.

**YOLO11s** - вход `1×3×640×640`: letterbox как у YOLOv5s, BGR→RGB, `/255`. Модель корректно
загружается и работает через `cv2.dnn.readNetFromONNX` в OpenCV 5.1.0.95 без несовместимых
операций. Выход `[1, 84, 8400]` транспонируется к `[8400, 84]`: `cx, cy, w, h` и 80 оценок
классов без отдельного objectness.

## Реализованные классы и функции

- `main.py`: `cli_argument_parser` (аргументы и проверки), `run`, `_process_video_or_validation`,
  `main`; при ошибках возвращает код 1, при `Ctrl+C` - 130, ресурсы освобождаются в `finally`.
- `image_utils.py`: `Detection` (рамка, класс, уверенность); `read_image` и `save_image` через
  `np.fromfile`/`cv2.imdecode` и `cv2.imencode`; `read_classnames`; `Image` с методами `blob`
  (тензор `[1, 3, H, W]`) и `restore` (обратный пересчёт координат letterbox).
- `frames.py`: `FrameReader` (`create`, `batches`, `release`), `DirectoryFrameReader`,
  `VideoFrameReader`; `FrameWriter` (`create`, `write_batch`, `write_all`, `release`),
  `DirectoryFrameWriter`, `VideoFrameWriter`.
- `models.py`: абстрактный `ModelWrapper` с `set_input`, `inference`, `decode`, `process_output`
  (восстановление координат, NMS, сортировка) и `detect`; наследники `YOLOv5`, `YOLOX`, `YOLO11`;
  реестр `MODELS`.
- `pipelines.py`: `image_inference_pipeline`, `video_inference_pipeline`.
- `metrics.py`: `load_ground_truth` (только `CAR`), `calculate_frame_stats` (жадное сопоставление
  по IoU), `evaluate_dataset`, `calculate_metrics`.
- `visualization.py`: `draw_rectangles` - рамки и подписи `CAR <confidence>`.

## Методика валидации

Предсказания в кадре сортируются по убыванию уверенности. Каждое сопоставляется с ещё не занятой
GT-рамкой с максимальным IoU; при `IoU ≥ --iou` это TP, иначе FP. Несопоставленные GT-рамки дают
FN. Кадры без GT считаются кадрами с пустым списком разметки, поэтому все детекции на них - FP.

$$
TPR = \frac{TP}{TP + FN}, \qquad FDR = \frac{FP}{FP + TP}.
$$
