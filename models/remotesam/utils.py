from typing import Annotated, List

import cv2
import numpy as np


def M2B_woEPOC(mask, probs, conf_threshold, box_type):
    boxes = []
    num_connect, label_mtrix, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    for i in range(1, num_connect):
        # confidence
        box_mask = np.where(label_mtrix == i, 1, 0).astype(np.uint8)
        conf = np.sum(probs * box_mask) / stats[i][-1]
        if conf < conf_threshold:
            continue
        # bnbox
        if box_type == "hbb":
            x, y, w, h, _ = stats[i]
            boxes.append([x, y, x + w, y + h, conf])
        elif box_type == "obb":
            countour, _ = cv2.findContours(
                box_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            rec = cv2.minAreaRect(countour[0])
            box = cv2.boxPoints(rec).astype(int)
            boxes.append(
                [
                    box[0][0],
                    box[0][1],
                    box[1][0],
                    box[1][1],
                    box[2][0],
                    box[2][1],
                    box[3][0],
                    box[3][1],
                    conf,
                ]
            )

    return boxes


def box1_in_box2(box1, box2):
    # cv2 implementation, change to shapely recommended
    assert len(box1) == 5 or len(box1) == 9, (
        f"len(box) should be 5 or 9, but got {len(box1)}"
    )
    assert len(box2) == 5 or len(box2) == 9, (
        f"len(box) should be 5 or 9, but got {len(box2)}"
    )

    if len(box1) == 5:
        # expand to 4 points
        x1, y1, x2, y2 = box1[0], box1[1], box1[2], box1[3]
        box1 = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        x1, y1, x2, y2 = box2[0], box2[1], box2[2], box2[3]
        box2 = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    else:
        box1 = np.array(box1[:-1]).reshape(-1, 2)
        box2 = np.array(box2[:-1]).reshape(-1, 2)

    w = max(box1[:, 0].max(), box2[:, 0].max())
    h = max(box1[:, 1].max(), box2[:, 1].max())

    canvas1 = np.zeros((h, w), dtype=np.uint8)
    canvas2 = np.zeros((h, w), dtype=np.uint8)

    cv2.fillPoly(canvas1, [box1], 1)
    cv2.fillPoly(canvas2, [box2], 1)

    return np.logical_and(canvas1, canvas2).sum() == canvas1.sum()


def M2B(
    mask,
    probs,
    *,
    box_type,
    conf_threshold=0.01,
    remove_inner=True,
) -> List[Annotated[List[float], 9]]:
    """
    Convert mask to bounding box.
    Args:
        :param mask: original mask from model
        :param probs: probability map from model
        :param box_type: 'hbb' or 'obb'
        :param conf_threshold: confidence threshold
        :param remove_inner: whether to remove inner boxes
    Returns:
        :return: boxes: list of bounding boxes
    """

    assert box_type in ["hbb", "obb"], (
        f"box_type should be 'hbb' or 'obb', but got {box_type}"
    )

    boxes = M2B_woEPOC(mask, probs, conf_threshold, box_type)

    # remove small box contained in large box
    if remove_inner:
        indice = []
        for i in range(len(boxes)):
            for j in range(len(boxes)):
                if i == j:
                    continue
                if box1_in_box2(boxes[i], boxes[j]):
                    indice.append(i)
        boxes = [boxes[i] for i in range(len(boxes)) if i not in indice]

    return boxes
