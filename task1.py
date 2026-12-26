from pathlib import Path

import cv2

from coco import classes_of, load_dataset, load_image, sample_ids
from detector import YoloDetector

MODEL_DIR = Path("data")
OUTPUT_DIR = Path("results/task1")
IMAGE_COUNT = 10
SEED = 7
THRESHOLD = 0.5


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detector = YoloDetector(model_dir=MODEL_DIR)
    dataset = load_dataset()

    for image_id in sample_ids(dataset=dataset, count=IMAGE_COUNT, seed=SEED):
        name = dataset.files[image_id]
        image = load_image(file_name=name)
        candidates = detector.candidates(image=image, threshold=THRESHOLD)
        detections = detector.select(
            candidates=candidates,
            threshold=THRESHOLD,
        )
        cv2.imwrite(
            filename=str(OUTPUT_DIR / name),
            img=detector.draw(image=image, detections=detections),
        )
        truth = classes_of(dataset=dataset, image_id=image_id)
        print(
            name,
            f"truth: {sorted(detector.classes[c] for c in truth)}",
            f"found: {[detector.classes[d.class_id] for d in detections]}",
            sep="\n  ",
        )


if __name__ == "__main__":
    main()
