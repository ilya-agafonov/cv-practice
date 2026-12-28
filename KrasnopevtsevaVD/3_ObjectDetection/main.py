from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from frames import (
    FrameReader,
    FrameWriter,
    read_image,
)
from detectors import (
    Detection, Image, ModelWrapper, YoloV5Wrapper,
    read_classnames,
)
from evaluation import (
    calculate_metrics,
    evaluate_dataset,
    load_ground_truth,
)


MODEL_REGISTRY = {
    "yolov5s": {"cls": YoloV5Wrapper, "weights": "models/yolov5s.onnx", "names": "coco.names"},
    "yolov5n": {"cls": YoloV5Wrapper, "weights": "models/yolov5n.onnx", "names": "coco.names"},
    "yolov8n": {"cls": YoloV5Wrapper, "weights": "models/yolov8n.onnx", "names": "coco.names"},
}

def build_model(name: str, conf: float, nms: float) -> ModelWrapper:
    cfg = MODEL_REGISTRY[name]
    names = read_classnames(cfg["names"])
    return cfg["cls"](cfg["weights"], names, conf_threshold=conf, nms_threshold=nms)


def draw_rectangles(image: np.ndarray, detections: list[Detection],
                    color: tuple[int, int, int] = (0, 255, 0),
                    thickness: int = 2) -> np.ndarray:

    out = image.copy()
    for d in detections:
        x1, y1, x2, y2 = int(round(d.x1)), int(round(d.y1)), int(round(d.x2)), int(round(d.y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{d.class_name} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def image_inference_pipeline(model: ModelWrapper, input_path: str,
                             output: str | None = None,
                             show: bool = False) -> list[Detection]:

    img = read_image(input_path)
    im = Image(img)
    dets = model.detect(im)
    print(f"[image] {input_path}: найдено {len(dets)} объектов CAR")
    for i, d in enumerate(dets):
        print(f"  [{i}] {d.class_name} {d.score:.3f} "
              f"bbox=({d.x1:.1f}, {d.y1:.1f}, {d.x2:.1f}, {d.y2:.1f})")

    if output or show:
        vis = draw_rectangles(img, dets)
        if output:
            if os.path.isdir(output) or not os.path.splitext(output)[1]:
                os.makedirs(output, exist_ok=True)
                out_path = os.path.join(output, os.path.basename(input_path))
            else:
                out_path = output
                os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            cv2.imwrite(out_path, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            print(f"  сохранено: {out_path}")
        if show:
            cv2.imshow("detections", vis)
            print("  нажми любую клавишу для закрытия окна...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    return dets


def video_inference_pipeline(model: ModelWrapper, input_path: str,
                             output: str | None = None,
                             show: bool = False,
                             step: int = 1) -> dict[int, list[Detection]]:

    reader = FrameReader.create(input_path, step=step)
    print(f"[video] источник: {input_path}, кадров: {len(reader)}")

    writer: FrameWriter | None = None
    first_id = first_img = None
    if output:
        first = next(iter(reader), None)
        if first is None:
            print("[video] нет кадров")
            reader.release()
            return {}
        first_id, first_img = first
        h, w = first_img.shape[:2]
        fps = getattr(reader, "fps", 25.0) / step if hasattr(reader, "fps") else 25.0 / step
        writer = FrameWriter.create(output, fps=fps, size=(w, h))

    results: dict[int, list[Detection]] = {}
    t0 = time.time()

    def process(frame_id: int, img: np.ndarray) -> bool:
        dets = model.detect(Image(img))
        results[frame_id] = dets
        vis = draw_rectangles(img, dets) if (writer or show) else img
        if writer:
            writer.write(vis, frame_id)
        if show:
            cv2.imshow("detections", vis)
            if cv2.waitKey(1) & 0xFF == 27: 
                return False
        return True

    if writer and first_img is not None:
        if not process(first_id, first_img):
            writer.release()
            reader.release()
            return results

    for fid, img in reader:
        if not process(fid, img):
            break

    if writer:
        writer.release()
    reader.release()
    if show:
        cv2.destroyAllWindows()
    print(f"[video] обработано {len(results)} кадров за {time.time() - t0:.1f} с")
    return results


def validate_pipeline(model: ModelWrapper, input_path: str, annotations: str,
                      output: str | None = None, step: int = 1,
                      iou_threshold: float = 0.5,
                      log_path: str | None = None) -> dict:
    gt = load_ground_truth(annotations)
    print(f"[validate] разметка: {len(gt)} кадров, {sum(len(v) for v in gt.values())} CAR")

    reader = FrameReader.create(input_path, step=step)
    print(f"[validate] источник: {input_path}, кадров: {len(reader)}")

    writer: FrameWriter | None = None
    first_id = first_img = None
    if output:
        first = next(iter(reader), None)
        if first is None:
            print("[validate] нет кадров")
            reader.release()
            return {}
        first_id, first_img = first
        h, w = first_img.shape[:2]
        fps = getattr(reader, "fps", 25.0) / step if hasattr(reader, "fps") else 25.0 / step
        writer = FrameWriter.create(output, fps=fps, size=(w, h))

    pairs = []
    t0 = time.time()

    def handle(fid, img):
        dets = model.detect(Image(img))
        pairs.append((fid, dets))
        if writer:
            writer.write(draw_rectangles(img, dets), fid)

    if writer and first_img is not None:
        handle(first_id, first_img)

    for fid, img in reader:
        handle(fid, img)

    if writer:
        writer.release()
    reader.release()
    print(f"[validate] инференс: {len(pairs)} кадров за {time.time() - t0:.1f} с")

    stats = evaluate_dataset(pairs, gt, iou_threshold=iou_threshold)
    metrics = calculate_metrics(stats)

    print("\n Метрики")
    print(json.dumps(metrics, indent=2, ensure_ascii=False, default=str))

    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"model: {getattr(model, 'model_path', '')}\n")
            f.write(f"input: {input_path}\n")
            f.write(f"annotations: {annotations}\n")
            f.write(json.dumps(metrics, indent=2, ensure_ascii=False, default=str))
            f.write("\n")
        print(f"[validate] лог сохранён: {log_path}")
    return metrics

def cli_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Детектирование автомобилей (CAR) с OpenCV DNN")
    parser.add_argument("mode", choices=["image", "video", "validate"],
                        help="режим запуска")
    parser.add_argument("--input", required=True, help="изображение / видео / папка с кадрами")
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), default="yolov5s",
                        help="выбор модели (по умолчанию yolov5s)")
    parser.add_argument("--output", default=None,
                        help="куда сохранить результаты (файл видео, папка или изображение)")
    parser.add_argument("--annotations", default=None,
                        help="файл разметки (обязателен для validate)")
    parser.add_argument("--confidence", type=float, default=0.25,
                        help="порог уверенности (по умолчанию 0.25)")
    parser.add_argument("--nms", type=float, default=0.45,
                        help="порог NMS (по умолчанию 0.45)")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="порог IoU для метрик (по умолчанию 0.5)")
    parser.add_argument("--step", type=int, default=1,
                        help="интервал отбора кадров (по умолчанию 1)")
    parser.add_argument("--show", action="store_true", help="показать окно с результатом")
    parser.add_argument("--log", default=None,
                        help="путь к файлу лога (UTF-8); по умолчанию не пишется")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = cli_argument_parser()
    args = parser.parse_args(argv)

    if args.mode == "validate" and not args.annotations:
        parser.error("--annotations обязателен для режима validate")

    print(f"[main] режим={args.mode}, модель={args.model}, input={args.input}")
    model = build_model(args.model, args.confidence, args.nms)
    print(f"[main] модель загружена: {args.model}")

    try:
        if args.mode == "image":
            image_inference_pipeline(model, args.input, args.output, args.show)
        elif args.mode == "video":
            video_inference_pipeline(model, args.input, args.output, args.show, args.step)
        elif args.mode == "validate":
            validate_pipeline(model, args.input, args.annotations,
                              args.output, args.step, args.iou, args.log)
    except KeyboardInterrupt:
        print("\n[main] прервано пользователем")
        return 130
    except Exception as e:
        print(f"[main] ошибка: {e}")
        return 1

    print("[main] готово")
    return 0


if __name__ == "__main__":
    sys.exit(main())