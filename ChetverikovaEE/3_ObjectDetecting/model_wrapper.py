"""
Обёртки над ONNX-моделями детектирования для DNN-модуля OpenCV.

Реализован абстрактный класс ModelWrapper (загрузка ONNX, set_input,
inference, process_output) и три конкретных наследника:

  SSDMobileNetModel - SSD MobileNet v1 (ONNX Model Zoo, COCO-90).
      Подготовленный вариант без NMS внутри графа (см. prepare_ssd_model.py):
      сеть выдаёт кодировки боксов относительно якорей и оценки классов.
  YoloV4TinyModel   - YOLOv4-tiny (COCO-80), сырые выходы двух голов.
  RetinaNetModel    - RetinaNet ResNet50-FPN (ONNX Model Zoo, COCO-80),
                      сырые выходы пирамидальных голов P3..P7.

Постобработка каждого формата выхода (SSD-декодер, YOLO-декодер, RetinaNet)
реализована в коде; подавление не-максимумов выполняется средствами
cv2.dnn.NMSBoxes.
"""
import os
from abc import ABC, abstractmethod

import cv2
import numpy as np

from image_utils import Image, read_classnames

# Якоря YOLOv4-tiny (стандартные из конфигурации Darknet, пиксели при 416x416)
# 13x13 (мелкая сетка, крупные объекты) и 26x26 (крупная сетка, мелкие объекты)
YOLOV4_TINY_ANCHORS = {
    13: np.array([[81, 82], [135, 169], [344, 319]], dtype=np.float32),
    26: np.array([[10, 14], [23, 27], [37, 58]], dtype=np.float32),
}

# Параметры якорей RetinaNet (исходная конверсия - NVIDIA retinanet-examples,
# модель retinanet-9 из ONNX Model Zoo); пиксели при входе 640x480
RETINANET_RATIOS = (1.0, 2.0, 0.5)
RETINANET_SCALES = tuple(4.0 * 2.0 ** (i / 3.0) for i in range(3))
RETINANET_STRIDES = (8, 16, 32, 64, 128)


class Detection:
    """Результат детектирования одного объекта.

    Координаты прямоугольника (x1, y1, x2, y2) заданы в пикселях исходного
    кадра (левый верхний и правый нижний углы).
    """

    __slots__ = ("x1", "y1", "x2", "y2", "class_name", "class_id", "confidence")

    def __init__(self, x1, y1, x2, y2, class_name, class_id, confidence):
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.x2 = float(x2)
        self.y2 = float(y2)
        self.class_name = str(class_name)
        self.class_id = int(class_id)
        self.confidence = float(confidence)

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    def clip(self, frame_shape):
        """Обрезает прямоугольник по границам кадра (in-place)."""
        h, w = frame_shape[:2]
        self.x1 = max(0.0, min(self.x1, w))
        self.y1 = max(0.0, min(self.y1, h))
        self.x2 = max(0.0, min(self.x2, w))
        self.y2 = max(0.0, min(self.y2, h))
        return self

    def __repr__(self):
        return ("Detection(class=%s, conf=%.3f, box=(%.0f, %.0f, %.0f, %.0f))"
                % (self.class_name, self.confidence, self.x1, self.y1, self.x2, self.y2))


def sigmoid(x):
    """Численно устойчивая сигмоида."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class ModelWrapper(ABC):
    """Абстрактная обёртка над моделью детектирования в формате ONNX.

    Общая схема работы:
      detect(frame) = preprocess -> set_input -> inference -> process_output

    Наследник обязан определить:
      input_size      - входной размер сети (width, height);
      preprocess      - подготовку входного тензора;
      output_names    - имена выходных слоёв сети;
      decode_outputs  - декодирование выходных тензоров в объекты Detection.
    """

    def __init__(self, model_path, classnames_path,
                 conf_threshold=0.5, nms_threshold=0.4, target_classes=None):
        self.net = self._load_model(model_path)
        self.class_names = read_classnames(classnames_path)
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold)
        self.target_classes = [c.lower() for c in (target_classes or [])]

    # --- загрузка модели ---------------------------------------------------
    @staticmethod
    def _load_model(model_path):
        """Загрузка ONNX-модели средствами модуля DNN библиотеки OpenCV."""
        if not os.path.isfile(model_path):
            raise FileNotFoundError("Файл модели не найден: %s" % model_path)
        net = cv2.dnn.readNetFromONNX(model_path)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return net

    @property
    @abstractmethod
    def input_size(self):
        """Входной размер сети (width, height)."""

    @abstractmethod
    def preprocess(self, frame):
        """Подготовка входных данных: нормализация и тензор (1, C, H, W).

        :return: (blob, mapping) - blob для setInput и словарь параметров
                 преобразования координат (масштаб, сдвиги letterbox).
        """

    @abstractmethod
    def output_names(self):
        """Имена выходных слоёв сети (None - все unconnected выходы)."""

    @abstractmethod
    def decode_outputs(self, outputs, frame_shape, mapping):
        """Декодирование предсказаний в список Detection (координаты в пикселях кадра)."""

    # --- методы вывода модели (по заданию) ----------------------------------
    def set_input(self, blob):
        """Подготовка входных данных: установка входного тензора сети."""
        self.net.setInput(blob)

    def inference(self):
        """Выполнение прямого прохода сети.

        Для модели с одним выходом cv2.dnn возвращает ndarray, для нескольких -
        кортеж ndarray; результат всегда нормализуется к списку массивов.
        """
        names = self.output_names()
        if names is None:
            names = self.net.getUnconnectedOutLayersNames()
        outputs = self.net.forward(names)
        if isinstance(outputs, np.ndarray):
            outputs = [outputs]
        return list(outputs)

    def process_output(self, outputs, frame_shape, mapping):
        """Постобработка: декодирование предсказаний, преобразование координат,
        фильтрация вырожденных прямоугольников и подавление не-максимумов."""
        detections = self.decode_outputs(outputs, frame_shape, mapping)
        detections = [d for d in detections
                      if d.width >= 4 and d.height >= 4]
        detections = self._filter_classes(detections)
        return self._apply_nms(detections)

    # --- полный цикл детектирования одного кадра ----------------------------
    def detect(self, frame):
        """Детектирование объектов на одном кадре.

        :param frame: кадр BGR (H, W, 3) uint8
        :return: список Detection
        """
        blob, mapping = self.preprocess(frame)
        self.set_input(blob)
        outputs = self.inference()
        return self.process_output(outputs, frame.shape, mapping)

    # --- вспомогательные операции постобработки ------------------------------
    def _filter_classes(self, detections):
        """Фильтрация детекций по списку целевых классов (без учёта регистра)."""
        if not self.target_classes:
            return detections
        return [d for d in detections if d.class_name.lower() in self.target_classes]

    def _apply_nms(self, detections):
        """Подавление не-максимумов (cv2.dnn.NMSBoxes), отдельно для каждого класса."""
        if not detections:
            return []
        result = []
        classes = {d.class_name for d in detections}
        for class_name in classes:
            group = [d for d in detections if d.class_name == class_name]
            boxes = [[d.x1, d.y1, d.width, d.height] for d in group]
            scores = [d.confidence for d in group]
            indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.nms_threshold)
            indices = np.array(indices).reshape(-1) if len(indices) else []
            result.extend(group[int(i)] for i in indices)
        result.sort(key=lambda d: -d.confidence)
        return result

    @staticmethod
    def scale_boxes(boxes, frame_shape, mapping):
        """Преобразование координат из системы входного тензора в пиксели кадра.
        :param boxes: ndarray (N, 4) в координатах входа сети (x1, y1, x2, y2)
        :param frame_shape: форма исходного кадра (H, W, C)
        :param mapping: параметры преобразования:
            "normalized"=True - координаты нормированы к [0..1] относительно входа;
            "letterbox"=True  - ресайз с сохранением пропорций (масштаб и сдвиги);
            иначе координаты заданы в пикселях входа сети.
        """
        h, w = frame_shape[:2]
        in_w, in_h = mapping["in_width"], mapping["in_height"]
        boxes = boxes.astype(np.float64)
        if mapping.get("normalized"):
            boxes[:, [0, 2]] *= w
            boxes[:, [1, 3]] *= h
        elif mapping.get("letterbox"):
            scale = mapping["scale"]
            pad_x, pad_y = mapping["pad_x"], mapping["pad_y"]
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
        else:
            boxes[:, [0, 2]] *= w / in_w
            boxes[:, [1, 3]] *= h / in_h
        return boxes


class SSDMobileNetModel(ModelWrapper):
    """SSD MobileNet v1 (ONNX Model Zoo), COCO-90, вход 300x300.

    Модель подготовлена скриптом prepare_ssd_model.py: из графа удалены
    NMS-постобработка и декодер боксов, поэтому сеть возвращает
      - оценки классов  [1, 1917, 91] (сигмоида применена, столбец 0 - фон);
      - кодировки боксов [1, 1917, 1, 4] (dy, dx, log dh, log dw).
    Декодирование выполняется по формуле TF FasterRcnnBoxCoder с якорями
    из файла ssd_mobilenet_anchors.npy.
    """

    OUTPUT_SCORES = "Postprocessor/convert_scores:0"
    OUTPUT_ENCODINGS = "concat:0"

    def __init__(self, model_path, classnames_path, anchors_path,
                 conf_threshold=0.5, nms_threshold=0.4, target_classes=None):
        super().__init__(model_path, classnames_path, conf_threshold,
                         nms_threshold, target_classes)
        if anchors_path is None or not os.path.isfile(anchors_path):
            raise FileNotFoundError("Файл якорей SSD не найден: %s" % anchors_path)
        self.anchors = np.load(anchors_path).astype(np.float32).reshape(-1, 4)

    @property
    def input_size(self):
        return (300, 300)

    def preprocess(self, frame):
        """Нормализация: (x - 127.5) / 127.5, каналы BGR -> RGB, размер 300x300."""
        image = Image(frame).resize(self.input_size)
        image.normalize(scale=1.0 / 127.5, mean=(127.5, 127.5, 127.5), swap_rb=True)
        mapping = {"in_width": self.input_size[0], "in_height": self.input_size[1],
                   "letterbox": False, "normalized": True}
        return image.to_4d_tensor(), mapping

    def output_names(self):
        return [self.OUTPUT_SCORES, self.OUTPUT_ENCODINGS]

    def decode_outputs(self, outputs, frame_shape, mapping):
        scores = outputs[0].reshape(-1, outputs[0].shape[-1])
        encodings = outputs[1].reshape(-1, 4)

        # Декодирование боксов (TF FasterRcnnBoxCoder; якоря (ymin,xmin,ymax,xmax))
        ymin_a, xmin_a, ymax_a, xmax_a = (self.anchors[:, 0], self.anchors[:, 1],
                                          self.anchors[:, 2], self.anchors[:, 3])
        h_a, w_a = ymax_a - ymin_a, xmax_a - xmin_a
        yc_a, xc_a = (ymax_a + ymin_a) / 2.0, (xmax_a + xmin_a) / 2.0
        ycenter = encodings[:, 0] * 0.1 * h_a + yc_a
        xcenter = encodings[:, 1] * 0.1 * w_a + xc_a
        height = np.exp(encodings[:, 2] * 0.2) * h_a
        width = np.exp(encodings[:, 3] * 0.2) * w_a
        boxes = np.stack([xcenter - width / 2.0, ycenter - height / 2.0,
                          xcenter + width / 2.0, ycenter + height / 2.0], axis=1)

        # Класс и достоверность: столбец 0 - фон
        class_cols = scores[:, 1:].argmax(axis=1) + 1
        confidences = scores[np.arange(scores.shape[0]), class_cols]

        # Преобразование координат: нормированные -> пиксели кадра
        boxes = self.scale_boxes(boxes, frame_shape, mapping)

        detections = []
        for idx in np.where(confidences >= self.conf_threshold)[0]:
            det = Detection(boxes[idx, 0], boxes[idx, 1], boxes[idx, 2], boxes[idx, 3],
                            self.class_names.resolve(class_cols[idx]),
                            class_cols[idx], confidences[idx])
            detections.append(det.clip(frame_shape))
        return detections


class YoloV4TinyModel(ModelWrapper):
    """YOLOv4-tiny (COCO-80), вход 416x416, две выходные головы 13x13 и 26x26.

    Сеть возвращает сырые тензоры [1, 255, S, S] (3 якоря по 85 значений:
    tx, ty, tw, th, objectness, 80 оценок классов). Декодирование - по
    правилам Darknet: сигмоида для координат центра и вероятностей,
    экспонента для размеров, умножение на якоря.
    """

    @property
    def input_size(self):
        return (416, 416)

    def preprocess(self, frame):
        """Нормализация: x / 255, каналы BGR -> RGB, размер 416x416 (прямой ресайз)."""
        image = Image(frame).resize(self.input_size)
        image.normalize(scale=1.0 / 255.0, swap_rb=True)
        mapping = {"in_width": self.input_size[0], "in_height": self.input_size[1],
                   "letterbox": False, "normalized": False}
        return image.to_4d_tensor(), mapping

    def output_names(self):
        return None  # все unconnected выходы (две головы)

    def decode_outputs(self, outputs, frame_shape, mapping):
        detections = []
        in_w, in_h = self.input_size
        for output in outputs:
            grid = output.shape[-1]  # 13 или 26
            anchors = YOLOV4_TINY_ANCHORS[grid]
            pred = output.reshape(1, 3, 85, grid, grid)[0]

            # сетка строится отдельно для каждого масштаба
            gx = np.arange(grid).reshape(1, grid)
            grid_x, grid_y = gx, gx.T

            for n in range(3):
                pw, ph = anchors[n]
                tx = sigmoid(pred[n, 0])
                ty = sigmoid(pred[n, 1])
                tw = pred[n, 2]
                th = pred[n, 3]
                objectness = sigmoid(pred[n, 4])
                class_scores = sigmoid(pred[n, 5:])

                box_w = np.exp(tw) * pw / in_w
                box_h = np.exp(th) * ph / in_h
                box_x = (tx + grid_x) / grid
                box_y = (ty + grid_y) / grid

                scores = objectness * class_scores  # (80, S, S)
                class_ids = scores.argmax(axis=0)   # (S, S)
                confs = scores.max(axis=0)          # (S, S)

                x1 = (box_x - box_w / 2) * in_w
                y1 = (box_y - box_h / 2) * in_h
                x2 = x1 + box_w * in_w
                y2 = y1 + box_h * in_h

                boxes = np.stack([x1, y1, x2, y2], axis=-1).reshape(-1, 4)
                boxes = self.scale_boxes(boxes, frame_shape, mapping)
                flat_ids = class_ids.reshape(-1)
                flat_confs = confs.reshape(-1)

                for idx in np.where(flat_confs >= self.conf_threshold)[0]:
                    det = Detection(boxes[idx, 0], boxes[idx, 1], boxes[idx, 2], boxes[idx, 3],
                                    self.class_names.resolve(flat_ids[idx]),
                                    flat_ids[idx], flat_confs[idx])
                    detections.append(det.clip(frame_shape))
        return detections


class RetinaNetModel(ModelWrapper):
    """RetinaNet ResNet50-FPN (ONNX Model Zoo retinanet-9), COCO-80, вход 640x480.

    Сеть возвращает сырые тензоры голов пяти уровней пирамиды P3..P7:
      - классификация [1, 9·80, H, W]: канал c = якорь·80 + номер класса;
      - регрессия     [1, 9·4,  H, W]: канал c = якорь·4 + координата.
    Сигмоида уже применена внутри графа (оценки лежат в [0; 1]). Дельты боксов
    декодируются по формуле delta2box из NVIDIA retinanet-examples (исходного
    репозитория конверсии): центр = дельта · размер якоря + центр якоря,
    размер = exp(дельта) · размер якоря; размеры включают конвенцию "+1".
    """

    NUM_CLASSES = 80
    ANCHORS_PER_CELL = 9
    MEAN_BGR = (0.406, 0.456, 0.485)   # ImageNet-среднее в порядке BGR
    STD_BGR = (0.225, 0.224, 0.229)    # ImageNet-std в порядке BGR

    def __init__(self, model_path, classnames_path,
                 conf_threshold=0.5, nms_threshold=0.4, target_classes=None):
        super().__init__(model_path, classnames_path, conf_threshold,
                         nms_threshold, target_classes)
        self._anchors_cache = {}  # кэш якорей по уровню пирамиды

    @property
    def input_size(self):
        return (640, 480)

    def preprocess(self, frame):
        """ImageNet-нормализация: (x/255 - mean)/std, каналы BGR -> RGB, размер 640x480.

        Параметры препроцессинга взяты из документации ONNX Model Zoo
        (нормализация ImageNet: mean = [0.485, 0.456, 0.406],
        std = [0.229, 0.224, 0.225], RGB).
        """
        image = Image(frame).resize(self.input_size)
        image.normalize(scale=1.0 / (255.0 * np.asarray(self.STD_BGR, dtype=np.float32)),
                        mean=tuple(255.0 * m for m in self.MEAN_BGR),
                        swap_rb=True)
        mapping = {"in_width": self.input_size[0], "in_height": self.input_size[1],
                   "letterbox": False, "normalized": False}
        return image.to_4d_tensor(), mapping

    def output_names(self):
        return None  # все unconnected выходы (5 голов классификации + 5 регрессии)

    def _cell_anchors(self, stride):
        """Якоря одной ячейки (9, 4) по формуле generate_anchors retinanet-examples.

        w = stride / sqrt(ratio) · scale, h = w · ratio; центр якоря находится
        в точке (stride/2, stride/2) - в центре ячейки.
        """
        key = ("cell", stride)
        if key not in self._anchors_cache:
            scales = np.repeat(RETINANET_SCALES, len(RETINANET_RATIOS))    # scale-major
            ratios = np.asarray(RETINANET_RATIOS * len(RETINANET_SCALES))  # ratio-minor
            widths = np.sqrt(stride * stride / ratios)
            dwh = np.stack([widths, widths * ratios], axis=1)  # (w, h) каждой пары
            xy1 = 0.5 * (stride - dwh * scales[:, None])
            xy2 = 0.5 * (stride + dwh * scales[:, None])
            self._anchors_cache[key] = np.concatenate([xy1, xy2], axis=1).astype(np.float32)
        return self._anchors_cache[key]

    def _level_anchors(self, stride, h_grid, w_grid):
        """Якоря уровня (N, 4) с привязкой к левому верхнему углу ячейки.

        Порядок перечисления совпадает с порядком позиций тензора:
        (y, x) по строкам, якорь - младший индекс.
        """
        key = ("level", stride, h_grid, w_grid)
        if key not in self._anchors_cache:
            cell = self._cell_anchors(stride)
            ox = np.broadcast_to((np.arange(w_grid) * stride).reshape(1, w_grid),
                                 (h_grid, w_grid))                     # сдвиг по X
            oy = np.broadcast_to((np.arange(h_grid) * stride).reshape(h_grid, 1),
                                 (h_grid, w_grid))                     # сдвиг по Y
            # смещения применяются к координатам строго по осям:
            # столбцы (x1, y1, x2, y2) -> (ox, oy, ox, oy)
            offsets = np.stack([ox, oy, ox, oy], axis=-1)              # (H, W, 4)
            anchors = (cell.reshape(1, 1, 9, 4)
                       + offsets[..., None, :]).reshape(-1, 4)        # (H·W·9, 4)
            self._anchors_cache[key] = anchors.astype(np.float32)
        return self._anchors_cache[key]

    def decode_outputs(self, outputs, frame_shape, mapping):
        cls_heads = [np.asarray(o) for o in outputs
                     if np.asarray(o).ndim == 4 and np.asarray(o).shape[1] == 720]
        box_heads = [np.asarray(o) for o in outputs
                     if np.asarray(o).ndim == 4 and np.asarray(o).shape[1] == 36]

        # сопоставление голов классификации и регрессии по размеру сетки,
        # упорядочивание уровней по stride (P3 -> P7)
        levels = []
        for cls_map in cls_heads:
            w_grid = cls_map.shape[3]
            stride = self.input_size[0] // w_grid
            box_map = next(b for b in box_heads if b.shape[3] == w_grid)
            levels.append((stride, cls_map[0], box_map[0]))
        levels.sort(key=lambda item: item[0])

        all_boxes, all_scores = [], []
        for stride, cls_map, box_map in levels:
            h_grid, w_grid = cls_map.shape[1], cls_map.shape[2]
            n_pos = h_grid * w_grid
            anchors = self._level_anchors(stride, h_grid, w_grid)

            # канал c: якорь c // 80, класс c % 80 (сигмоида уже в графе)
            scores = cls_map.reshape(720, n_pos).T.reshape(-1, self.NUM_CLASSES)
            # канал c: якорь c // 4, координата c % 4 (dx, dy, dw, dh)
            deltas = box_map.reshape(36, n_pos).T.reshape(-1, 4)

            # декодирование delta2box: конвенция "+1" в размерах
            wh_anchors = anchors[:, 2:] - anchors[:, :2] + 1.0
            centers = anchors[:, :2] + 0.5 * wh_anchors
            pred_centers = deltas[:, :2] * wh_anchors + centers
            pred_wh = np.exp(deltas[:, 2:]) * wh_anchors
            in_w, in_h = self.input_size
            x1 = np.clip(pred_centers[:, 0] - 0.5 * pred_wh[:, 0], 0, in_w - 1)
            y1 = np.clip(pred_centers[:, 1] - 0.5 * pred_wh[:, 1], 0, in_h - 1)
            x2 = np.clip(pred_centers[:, 0] + 0.5 * pred_wh[:, 0] - 1.0, 0, in_w - 1)
            y2 = np.clip(pred_centers[:, 1] + 0.5 * pred_wh[:, 1] - 1.0, 0, in_h - 1)
            all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))
            all_scores.append(scores)

        boxes = np.concatenate(all_boxes)
        scores = np.concatenate(all_scores)
        class_ids = scores.argmax(axis=1)
        confidences = scores.max(axis=1)

        boxes = self.scale_boxes(boxes, frame_shape, mapping)
        detections = []
        for idx in np.where(confidences >= self.conf_threshold)[0]:
            det = Detection(boxes[idx, 0], boxes[idx, 1], boxes[idx, 2], boxes[idx, 3],
                            self.class_names.resolve(class_ids[idx]),
                            class_ids[idx], confidences[idx])
            detections.append(det.clip(frame_shape))
        return detections


# Реестр доступных моделей (имя -> фабричный класс)
MODEL_REGISTRY = {
    "ssd_mobilenet": SSDMobileNetModel,
    "yolov4_tiny": YoloV4TinyModel,
    "retinanet": RetinaNetModel,
}


def create_model(args):
    """Фабрика моделей: создаёт обёртку по разобранным аргументам командной строки."""
    wrapper_cls = MODEL_REGISTRY[args.model]
    kwargs = {
        "model_path": args.model_path,
        "classnames_path": args.classnames,
        "conf_threshold": args.conf_threshold,
        "nms_threshold": args.nms_threshold,
        "target_classes": args.target_classes,
    }
    if args.model == "ssd_mobilenet":
        kwargs["anchors_path"] = args.anchors
    return wrapper_cls(**kwargs)
