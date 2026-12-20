# -*- coding: utf-8 -*-
# Evaluation preprocessing follows ByteTrack's YOLOX data_augment.py.
# Original YOLOX preprocessing copyright (c) Megvii, Inc. and its affiliates.
# GlideMOT combines the resize and normalization steps; see NOTICE and
# THIRD_PARTY_LICENSES/YOLOX-APACHE-2.0.txt (2026-12-13).
"""YOLOX-X detection export.

The weights
-----------
MOT17 uses ByteTrack's YOLOX-X ablation weights (CrowdHuman + the first half
of MOT17 train), which most trackers in the literature share (BoT-SORT,
BoostTrack, OC-SORT and BoxMOT use the same file). MOT20 and DanceTrack use the
ablation weights listed in docs/REPRODUCING.md.

Why re-run the detector instead of using MOT17's det/det.txt
------------------------------------------------------------
The public MOT17 detections remove the detector's raw uncertainty: there are
no near-duplicate boxes in a frame (largest pairwise IoU: FRCNN 0.300, DPM
0.499, SDP 0.493), and 74.2% of the confidences are exactly 1.000. Both
signals of GlideMOT need the raw detector output.

The weights were trained on the first half of MOT17 train, so evaluation uses
the second half (half-val, the standard ByteTrack ablation protocol); see
`mot17_io.half_val_range`.

Parameters
----------
  exp config     ByteTrack/exps/example/mot/yolox_x_ablation.py
                 (the file used to train these weights)
  test_size      (800, 1440)
  normalisation  mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                 (ImageNet), from the exp's get_eval_loader -> ValTransform
  main pool      conf_thre=0.1, nms_thre=0.7    (exp.test_conf / exp.nmsthre)
  loose pool     conf_thre=0.01, nms_thre=0.95  (set in this work to keep the
                 near-duplicate boxes)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

from .paths import add_source_to_path

BYTETRACK_ROOT = Path(os.environ.get("BYTETRACK_SRC", "ByteTrack"))
ABLATION_EXP = BYTETRACK_ROOT / "exps" / "example" / "mot" / "yolox_x_ablation.py"

# ByteTrack's evaluation normalisation (yolox_x_ablation.py:102-104)
_RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _ensure_yolox_importable() -> None:
    """Prepare the import of yolox (pip install, or a ByteTrack checkout given by BYTETRACK_SRC)."""
    import torch  # noqa: F401  (torch must come first, as in boxmot_bridge)
    add_source_to_path("BYTETRACK_SRC")


def preproc(img_bgr: np.ndarray, input_size: Tuple[int, int]
            ) -> Tuple[np.ndarray, float]:
    """Aspect-preserving resize with 114 padding at the bottom right, step by step as ByteTrack's `preproc`.

    Convert BGR to RGB, divide by 255, subtract the mean and divide by the
    standard deviation. ByteTrack's ValTransform passes these statistics to
    preproc. This exporter uses the fixed evaluation values above.
    """
    h, w = img_bgr.shape[:2]
    r = min(input_size[0] / h, input_size[1] / w)
    nh, nw = int(h * r), int(w * r)

    padded = np.full((input_size[0], input_size[1], 3), 114.0, dtype=np.float32)
    padded[:nh, :nw] = cv2.resize(img_bgr, (nw, nh),
                                  interpolation=cv2.INTER_LINEAR)
    padded = padded[:, :, ::-1]          # BGR -> RGB
    padded /= 255.0
    padded -= _RGB_MEAN
    padded /= _RGB_STD
    return np.ascontiguousarray(padded.transpose(2, 0, 1)), r


class YoloXDetector:
    """YOLOX-X with the ByteTrack MOT17 ablation weights.

    One forward pass can be decoded with several (conf_thre, nms_thre) settings
    (`decode()`). The network is the expensive part and NMS the cheap part, so the
    main and loose pools share one forward pass and differ only in
    post-processing.

    The model is built by hand instead of `get_exp(exp_file)`: the exp file
    imports `yolox.data.get_yolox_datadir`, which pulls in training dependencies
    such as `pycocotools`. Inference needs no data loader, and every parameter is
    visible in this file.
    """

    # === architecture: yolox_x_ablation.py:11-13 ===
    DEPTH = 1.33                     # YOLOX-X
    WIDTH = 1.25
    NUM_CLASSES = 1                  # single person class (ByteTrack training configuration)
    IN_CHANNELS = [256, 512, 1024]   # yolox_base.py:72
    # === inference: yolox_x_ablation.py:19,23-24 ===
    TEST_SIZE = (800, 1440)
    TEST_CONF = 0.1                  # exp.test_conf -> main pool
    NMS_THRE = 0.7                   # exp.nmsthre   -> main pool

    def __init__(self, weights: Path, device: str = "cuda", fp16: bool = False):
        _ensure_yolox_importable()
        import torch.nn as nn
        from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead
        from yolox.utils.model_utils import fuse_model

        self.input_size = self.TEST_SIZE
        self.num_classes = self.NUM_CLASSES
        self.default_conf = self.TEST_CONF
        self.default_nms = self.NMS_THRE

        backbone = YOLOPAFPN(self.DEPTH, self.WIDTH, in_channels=self.IN_CHANNELS)
        head = YOLOXHead(self.NUM_CLASSES, self.WIDTH, in_channels=self.IN_CHANNELS)
        model = YOLOX(backbone, head)

        # init_yolo of the original get_model (yolox_base.py:65-69) changes the BN eps/momentum.
        # This affects inference: without it the boxes shift, so it is done here too.
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps = 1e-3
                m.momentum = 0.03

        ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
        model.eval()
        # strict=True: if the hand-built architecture does not match the weights, fail
        # immediately instead of silently loading only part of them.
        model.load_state_dict(ckpt["model"], strict=True)
        model = fuse_model(model)                       # as in the original inference
        self.device = torch.device(device)
        self.fp16 = fp16
        self.model = model.to(self.device).eval()
        if fp16:
            self.model = self.model.half()

    @torch.no_grad()
    def forward(self, img_bgr: np.ndarray) -> Tuple[torch.Tensor, float]:
        """Run the network once; returns (raw_prediction, resize ratio r)."""
        blob, r = preproc(img_bgr, self.input_size)
        t = torch.from_numpy(blob).unsqueeze(0).to(self.device)
        if self.fp16:
            t = t.half()
        return self.model(t), r

    def decode(self, prediction: torch.Tensor, r: float,
               conf_thre: float, nms_thre: float) -> np.ndarray:
        """Decode one forward result with the given thresholds into Nx5 [x1, y1, x2, y2, conf] (image coordinates).

        Pass a clone: the original `postprocess` changes `prediction[:, :, :4]` in
        place (boxes.py:39, cxcywh -> xyxy), so decoding the same tensor twice would
        convert the boxes twice without an error.
        """
        from yolox.utils import postprocess
        out = postprocess(prediction.clone().float(), self.num_classes,
                          conf_thre, nms_thre)[0]
        if out is None or len(out) == 0:
            return np.zeros((0, 5), dtype=np.float32)
        out = out.cpu().numpy()
        # columns: x1, y1, x2, y2, obj_conf, class_conf, class_pred (boxes.py:53)
        boxes = out[:, :4] / r                       # back to image coordinates
        conf = out[:, 4] * out[:, 5]                 # final score = product of the two
        return np.concatenate([boxes, conf[:, None]], axis=1).astype(np.float32)

    def detect_multi(self, img_bgr: np.ndarray,
                     settings: Dict[str, Tuple[float, float]]
                     ) -> Dict[str, np.ndarray]:
        """One forward pass, several thresholds. settings: {name: (conf_thre, nms_thre)}."""
        pred, r = self.forward(img_bgr)
        return {k: self.decode(pred, r, c, n) for k, (c, n) in settings.items()}


def max_pairwise_iou(boxes: np.ndarray) -> float:
    """Largest pairwise IoU within a frame: shows whether NMS removed the near-duplicates.

    The same measure as used for the public MOT17 detections (FRCNN 0.300), so
    the numbers can be compared directly.
    """
    n = len(boxes)
    if n < 2:
        return 0.0
    a = boxes[:, :4]
    ix1 = np.maximum(a[:, None, 0], a[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], a[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], a[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], a[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    union = area[:, None] + area[None, :] - inter
    iou = np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(iou, 0.0)
    return float(iou.max())
