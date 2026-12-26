import csv
from pathlib import Path

import cv2
import numpy as np

from coco import load_dataset, load_image, sample_ids
from detector import Box, Detection, YoloDetector, draw_box
from metrics import f1, match, precision_recall, tally
from task1 import IMAGE_COUNT, MODEL_DIR, SEED

OUTPUT_DIR = Path("results/task2")
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
WORST_COUNT = 3
FP_COLOR = (0, 0, 255)
FN_COLOR = (0, 200, 0)
TOTAL = "all"
FIELDS = ("confidence", "file", "tp", "fp", "fn", "precision", "recall", "f1")


def text(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def table_row(
    threshold: float,
    name: str,
    counts: tuple[int, int, int],
) -> dict[str, object]:
    tp, fp, fn = counts
    precision, recall = precision_recall(tp=tp, fp=fp, fn=fn)
    return {
        "confidence": threshold,
        "file": name,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": text(value=precision),
        "recall": text(value=recall),
        "f1": text(value=f1(tp=tp, fp=fp, fn=fn)),
    }


def draw_errors(
    detector: YoloDetector,
    image: np.ndarray,
    detections: list[Detection],
    hits: list[bool],
    missed_boxes: list[Box],
) -> np.ndarray:
    pairs = list(zip(detections, hits, strict=True))
    result = detector.draw(image=image, detections=[d for d, h in pairs if h])
    result = detector.draw(
        image=result,
        detections=[d for d, h in pairs if not h],
        color=FP_COLOR,
    )
    for box in missed_boxes:
        draw_box(image=result, box=box, color=FN_COLOR)
    return result


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detector = YoloDetector(model_dir=MODEL_DIR)
    dataset = load_dataset()
    image_ids = sample_ids(dataset=dataset, count=IMAGE_COUNT, seed=SEED)
    images = {i: load_image(file_name=dataset.files[i]) for i in image_ids}
    candidates = {
        i: detector.candidates(image=images[i], threshold=min(THRESHOLDS))
        for i in image_ids
    }

    rows, results = [], {}
    for threshold in THRESHOLDS:
        for i in image_ids:
            detections = detector.select(
                candidates=candidates[i],
                threshold=threshold,
            )
            hits, missed = match(
                detections=detections,
                truth=dataset.objects[i],
            )
            results[threshold, i] = (detections, hits, missed)
            rows.append(
                table_row(
                    threshold=threshold,
                    name=dataset.files[i],
                    counts=tally(hits=hits, missed=missed),
                )
            )
        block = rows[-len(image_ids) :]
        total = table_row(
            threshold=threshold,
            name=TOTAL,
            counts=tuple(
                sum(row[key] for row in block) for key in ("tp", "fp", "fn")
            ),
        )
        rows.append(total)
        print(
            f"confidence {threshold}: precision {total['precision']}, "
            f"recall {total['recall']}, F1 {total['f1']}"
        )

    with (OUTPUT_DIR / "table.csv").open(mode="w", newline="") as file:
        writer = csv.DictWriter(f=file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rowdicts=rows)

    totals = [row for row in rows if row["file"] == TOTAL]
    best = max(totals, key=lambda row: float(row["f1"]))["confidence"]
    print(f"best confidence by F1: {best}")

    scores = {
        row["file"]: float(row["f1"])
        for row in rows
        if row["confidence"] == best
    }
    worst = sorted(image_ids, key=lambda i: scores[dataset.files[i]])
    for i in worst[:WORST_COUNT]:
        name = dataset.files[i]
        truth = dataset.objects[i]
        detections, hits, missed = results[best, i]
        cv2.imwrite(
            filename=str(OUTPUT_DIR / f"worst_{name}"),
            img=draw_errors(
                detector=detector,
                image=images[i],
                detections=detections,
                hits=hits,
                missed_boxes=[truth[j][1] for j in missed],
            ),
        )
        false = [
            detector.classes[d.class_id]
            for d, h in zip(detections, hits, strict=True)
            if not h
        ]
        print(
            f"{name}: F1 {scores[name]}",
            f"missed: {[detector.classes[truth[j][0]] for j in missed]}",
            f"false: {false}",
            sep="\n  ",
        )


if __name__ == "__main__":
    main()
