import itertools
from time import perf_counter

import cv2

from .evaluation import calculate_frame_stats, load_ground_truth
from .frame_io import IMAGE_TYPES, FrameWriter, frames
from .image_utils import draw_rectangles


def run(args, detector):
    validate = args.mode == "validate"
    truth = load_ground_truth(args.annotations) if validate else {}
    count = tp = fp = fn = 0
    elapsed = inference = 0.0
    with frames(args.input, args.stride, validate) as (source, fps):
        writer = FrameWriter(args.output, fps) if args.output else None
        try:
            start = perf_counter()
            for index, frame in itertools.islice(source, args.limit):
                if count == 0:
                    read_time = perf_counter() - start
                    detector.detect(frame, args.confidence)
                    start = perf_counter() - read_time
                model_start = perf_counter()
                predictions = detector.detect(frame, args.confidence)
                inference += perf_counter() - model_start
                if validate:
                    hits, false, missed = calculate_frame_stats(predictions, truth[index], args.iou)
                    tp += hits
                    fp += false
                    fn += missed
                else:
                    print(index, [(det.box, round(det.score, 3)) for det in predictions])
                if args.show or writer:
                    draw_rectangles(frame, predictions)
                if writer:
                    writer.write(index, frame)
                count += 1
                if args.show:
                    cv2.imshow("CAR", frame)
                    if cv2.waitKey(0 if args.input.is_file() and args.input.suffix.lower() in IMAGE_TYPES else 1) == 27:
                        break
            elapsed = perf_counter() - start
        finally:
            if writer:
                writer.release()
            if args.show:
                cv2.destroyAllWindows()
    if not count:
        raise ValueError("No frames")
    result = dict(model=args.model, device=detector.device, frames=count,
                  fps=round(count/elapsed, 2), detect_ms=round(1000*inference/count, 2))
    if validate:
        result.update(TP=tp, FP=fp, FN=fn, TPR=tp/(tp+fn) if tp+fn else None,
                      FDR=fp/(tp+fp) if tp+fp else None)
    return result
