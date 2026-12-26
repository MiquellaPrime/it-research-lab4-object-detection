from detector import Box, Detection

IOU_THRESHOLD = 0.5


def iou(a: Box, b: Box) -> float:
    dx = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    dy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    intersection = max(dx, 0) * max(dy, 0)
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union else 0.0


def match(
    detections: list[Detection],
    truth: list[tuple[int, Box]],
) -> tuple[list[bool], list[int]]:
    hits = [False] * len(detections)
    free = set(range(len(truth)))
    order = sorted(
        range(len(detections)),
        key=lambda i: detections[i].confidence,
        reverse=True,
    )
    for i in order:
        overlaps = {
            j: iou(a=detections[i].box, b=truth[j][1])
            for j in free
            if truth[j][0] == detections[i].class_id
        }
        best = max(overlaps, key=overlaps.get, default=None)
        if best is not None and overlaps[best] >= IOU_THRESHOLD:
            hits[i] = True
            free.remove(best)
    return hits, sorted(free)


def tally(hits: list[bool], missed: list[int]) -> tuple[int, int, int]:
    tp = sum(hits)
    return tp, len(hits) - tp, len(missed)


def precision_recall(
    tp: int,
    fp: int,
    fn: int,
) -> tuple[float | None, float | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return precision, recall


def f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
