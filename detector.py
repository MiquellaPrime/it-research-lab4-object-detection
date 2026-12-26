from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

INPUT_SIZE = 608
SCALE = 1 / 255
NMS_THRESHOLD = 0.4
BOX_COLOR = (0, 140, 255)

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    box: Box


class YoloDetector:
    def __init__(self, model_dir: Path) -> None:
        self._net = cv2.dnn.readNetFromDarknet(
            cfgFile=str(model_dir / "yolov4.cfg"),
            darknetModel=str(model_dir / "yolov4.weights"),
        )
        names = self._net.getLayerNames()
        self._layers = [
            names[i - 1] for i in self._net.getUnconnectedOutLayers()
        ]
        self.classes = (model_dir / "coco.names").read_text().splitlines()

    def candidates(
        self,
        image: np.ndarray,
        threshold: float,
    ) -> list[Detection]:
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            image=image,
            scalefactor=SCALE,
            size=(INPUT_SIZE, INPUT_SIZE),
            swapRB=True,
            crop=False,
        )
        self._net.setInput(blob=blob)
        rows = np.vstack(tup=self._net.forward(outBlobNames=self._layers))
        scores = rows[:, 5:]
        class_ids = scores.argmax(axis=1)
        confidences = scores.max(axis=1)

        # centre and size relative to the image -> top left corner in pixels
        boxes = rows[:, :4] * np.array(object=[width, height, width, height])
        boxes[:, :2] -= boxes[:, 2:] / 2

        return [
            Detection(
                class_id=int(class_ids[i]),
                confidence=float(confidences[i]),
                box=tuple(boxes[i].tolist()),
            )
            for i in np.flatnonzero(a=confidences >= threshold)
        ]

    @staticmethod
    def select(
        candidates: list[Detection],
        threshold: float,
        class_ids: tuple[int, ...] | None = None,
    ) -> list[Detection]:
        kept = [
            d
            for d in candidates
            if d.confidence >= threshold
            and (class_ids is None or d.class_id in class_ids)
        ]
        indices = cv2.dnn.NMSBoxesBatched(
            bboxes=[d.box for d in kept],
            scores=[d.confidence for d in kept],
            class_ids=[d.class_id for d in kept],
            score_threshold=threshold,
            nms_threshold=NMS_THRESHOLD,
        )
        return [kept[i] for i in indices]

    def draw(
        self,
        image: np.ndarray,
        detections: list[Detection],
        color: tuple[int, int, int] = BOX_COLOR,
    ) -> np.ndarray:
        result = image.copy()
        for d in detections:
            draw_box(image=result, box=d.box, color=color)
            x, y = round(number=d.box[0]), round(number=d.box[1])
            cv2.putText(
                img=result,
                text=f"{self.classes[d.class_id]} {d.confidence:.2f}",
                org=(x, max(y - 5, 12)),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.5,
                color=color,
                thickness=2,
            )
        return result


def draw_box(
    image: np.ndarray,
    box: Box,
    color: tuple[int, int, int],
) -> None:
    x, y, w, h = (round(number=v) for v in box)
    cv2.rectangle(
        img=image,
        pt1=(x, y),
        pt2=(x + w, y + h),
        color=color,
        thickness=2,
    )
