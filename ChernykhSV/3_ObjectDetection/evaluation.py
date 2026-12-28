def load_ground_truth(path: str, target_class: str = "CAR") -> dict:
    """Читает файл разметки mov03478_bboxes.txt.

    Формат строки: <frame_id> <class> <x1> <y1> <x2> <y2>
    Возвращает словарь, где:
      - индкес: номер кадра frame_id;
      - значение: список кортежей с координатами углов (x1, y1, x2, y2) всех рамок класса target_class на этом кадре.

    Пример возвращаемого значения:
      {
          0: [(339.0, 82.0, 446.0, 169.0), (96.0, 208.0, 235.0, 305.0)],
          1: [(334.0, 85.0, 438.0, 176.0)],
      }
    """
    ground_truth = {}
    target = target_class.upper()

    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            parts = line.split()
            if len(parts) < 6:
                continue

            frame_id = int(parts[0])
            class_name = parts[1].upper()
            if class_name != target:
                continue

            x1, y1, x2, y2 = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if frame_id not in ground_truth:
                ground_truth[frame_id] = []
            ground_truth[frame_id].append((x1, y1, x2, y2))

    return ground_truth


def iou(box_a: tuple, box_b: tuple) -> float:
    """ Вычисляет отношение пересечения прямоугольников к их объединению.

    Args:
        box_a (tuple): координаты первого прямоугольника (x1, y1, x2, y2)
        box_b (tuple): координаты второго прямоугольника (x1, y1, x2, y2)

    Returns:
        float: отношение пересечения к объединению
    """

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h # пересечение прямоугольников

    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area # объединение прямоугольников без пересечения

    return inter_area / union if union > 0.0 else 0.0


def calculate_frame_stats(
    gt_boxes: list,
    detections: list,
    iou_threshold: float = 0.5,
) -> tuple:
    """Подсчитывает (TP, FP, FN) для одного кадра.
    TP - количество найденных объектов
    FP - количество ложных срабатываний
    FN - количество пропущенных объектов

    Args:
        gt_boxes (list): размеченные рамки (x1, y1, x2, y2) для кадра 
        detections (list): детекции (x1, y1, x2, y2) для кадра
        iou_threshold (float, optional): порог IoU для считывания детекции как истинноположительной. Defaults to 0.5.

    Returns:
        tuple: (TP, FP, FN) для одного кадра
    """
    matched_gt = [False] * len(gt_boxes)
    tp = 0

    for det in sorted(detections, key=lambda d: -d["confidence"]):
        best_iou = 0.0
        best_idx = -1

        for idx, gt_box in enumerate(gt_boxes):
            if matched_gt[idx]:
                continue
            value = iou(det["box"], gt_box)
            if value > best_iou:
                best_iou = value
                best_idx = idx

        if best_iou >= iou_threshold and best_idx >= 0:
            matched_gt[best_idx] = True
            tp += 1

    fp = len(detections) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn


def calculate_metrics(tp: int, fp: int, fn: int) -> dict:
    """ Вычисляем TPR FDR по tp fp fn

    Args:
        tp (int): количество верно обнаруженных объектов
        fp (int): количество ложных срабатываний
        fn (int): количество пропущенных объектов

    Returns:
        dict: TPR и FDR
    """
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tpr": tpr,
        "fdr": fdr,
    }