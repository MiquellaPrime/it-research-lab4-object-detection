# Object detection with YOLOv4 and OpenCV

Pretrained YOLOv4 runs through the OpenCV DNN module (OpenCV 4.x), without
training.

## Setup

With [uv](https://docs.astral.sh/uv/):

```sh
uv sync
```

Or with pip (Python 3.13+):

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The model and the annotations are not stored in the repository. Download them
and put them in `data/`:

- `data/yolov4.weights`: [yolov4.weights][weights]
- `data/yolov4.cfg`: [yolov4.cfg][cfg]
- `data/coco.names`: [coco.names][names]
- `data/annotations/instances_val2017.json`: from
  [annotations_trainval2017.zip][annotations]

val2017 is used because test2017 has no public annotations. The scripts
download only the photos they need to `data/val2017`.

[weights]: https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights
[cfg]: https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg
[names]: https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names
[annotations]: http://images.cocodataset.org/annotations/annotations_trainval2017.zip

## Usage

With pip, run the scripts with `python` instead of `uv run python`.

Task 1, detection on 10 photos with at least 3 object classes each:

```sh
uv run python task1.py
```

Task 2, precision and recall for confidence 0.3, 0.5, 0.7 and 0.9 (a true
positive needs the same class and IoU of at least 0.5), and the 3 worst
photos:

```sh
uv run python task2.py
```

In the pictures of the worst photos true positives are orange, false
positives are red and missed objects are green.

Task 3, variant 5: horse and cow only, at the best confidence from task 2
(run task 2 first):

```sh
uv run python task3.py
```

The results are saved to `results/task1`, `results/task2` and `results/task3`.
