import csv
from pathlib import Path

import cv2
import numpy as np

from coco import load_dataset, load_image, variant_ids
from detector import YoloDetector
from task1 import MODEL_DIR
from task2 import OUTPUT_DIR as TASK2_DIR
from task2 import TOTAL

OUTPUT_DIR = Path("results/task3")
VARIANT_CLASS_IDS = (17, 19)
EXAMPLE_COUNT = 3
MIN_CLASSES = 5


def best_confidence(table: Path) -> float:
    with table.open(newline="") as file:
        totals = [r for r in csv.DictReader(f=file) if r["file"] == TOTAL]
    return float(max(totals, key=lambda r: float(r["f1"]))["confidence"])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detector = YoloDetector(model_dir=MODEL_DIR)
    dataset = load_dataset()
    threshold = best_confidence(table=TASK2_DIR / "table.csv")
    variant = [detector.classes[i] for i in VARIANT_CLASS_IDS]
    print(f"variant: {variant}, confidence from task 2: {threshold}")

    for image_id in variant_ids(
        dataset=dataset,
        class_ids=VARIANT_CLASS_IDS,
        min_classes=MIN_CLASSES,
        count=EXAMPLE_COUNT,
    ):
        name = dataset.files[image_id]
        image = load_image(file_name=name)
        candidates = detector.candidates(image=image, threshold=threshold)
        everything = detector.select(
            candidates=candidates,
            threshold=threshold,
        )
        filtered = detector.select(
            candidates=candidates,
            threshold=threshold,
            class_ids=VARIANT_CLASS_IDS,
        )
        # all classes on the left, the variant classes on the right
        cv2.imwrite(
            filename=str(OUTPUT_DIR / name),
            img=np.hstack(
                tup=[
                    detector.draw(image=image, detections=everything),
                    detector.draw(image=image, detections=filtered),
                ]
            ),
        )
        print(
            name,
            f"all: {[detector.classes[d.class_id] for d in everything]}",
            f"variant: {[detector.classes[d.class_id] for d in filtered]}",
            sep="\n  ",
        )


if __name__ == "__main__":
    main()
