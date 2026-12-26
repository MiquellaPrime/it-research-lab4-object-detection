import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from detector import Box

ANNOTATIONS = Path("data/annotations/instances_val2017.json")
IMAGE_DIR = Path("data/val2017")
IMAGE_URL = "http://images.cocodataset.org/val2017/"
MIN_CLASSES = 3


@dataclass(frozen=True)
class Dataset:
    files: dict[int, str]
    objects: dict[int, list[tuple[int, Box]]]


def load_dataset() -> Dataset:
    data = json.loads(s=ANNOTATIONS.read_text())
    # coco.names follows the category ids in ascending order
    category_ids = sorted(c["id"] for c in data["categories"])
    index = {category_id: i for i, category_id in enumerate(category_ids)}
    # a crowd box covers many objects, so such photos are left out
    crowded = {a["image_id"] for a in data["annotations"] if a["iscrowd"]}
    objects: dict[int, list[tuple[int, Box]]] = {}
    for a in data["annotations"]:
        if a["image_id"] not in crowded:
            item = (index[a["category_id"]], tuple(a["bbox"]))
            objects.setdefault(a["image_id"], []).append(item)
    return Dataset(
        files={i["id"]: i["file_name"] for i in data["images"]},
        objects=objects,
    )


def classes_of(dataset: Dataset, image_id: int) -> set[int]:
    return {class_id for class_id, _ in dataset.objects[image_id]}


def sample_ids(dataset: Dataset, count: int, seed: int) -> list[int]:
    pool = sorted(
        i
        for i in dataset.objects
        if len(classes_of(dataset=dataset, image_id=i)) >= MIN_CLASSES
    )
    random.Random(x=seed).shuffle(x=pool)
    return sorted(pool[:count])


def variant_ids(
    dataset: Dataset,
    class_ids: tuple[int, ...],
    min_classes: int,
    count: int,
) -> list[int]:
    found = []
    for i in dataset.objects:
        present = classes_of(dataset=dataset, image_id=i)
        if len(present) >= min_classes and present & set(class_ids):
            found.append((-len(present), i))
    return [i for _, i in sorted(found)[:count]]


def load_image(file_name: str) -> np.ndarray:
    path = IMAGE_DIR / file_name
    if not path.exists():
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        # renamed only when complete, so a broken download is not reused
        part = path.with_suffix(suffix=".part")
        urllib.request.urlretrieve(url=IMAGE_URL + file_name, filename=part)
        part.rename(target=path)
    return cv2.imread(filename=str(path))
