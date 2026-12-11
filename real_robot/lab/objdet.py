"""任务物体检测器（YOLO11n，ONNX，CPU，onnxruntime），只依赖 numpy / OpenCV。
模型：objdet.onnx（固定输入尺寸、不带内置 NMS，输出 (1, 4+类别数, 锚点数)，前 4 维是输入图像素坐标下的 cx, cy, w, h，
后面是已过 sigmoid 的各类分数）；元数据：objdet.json（类别名、输入尺寸、阈值、每类桌面位置点等）。
用法：
    det = Detector("models/objdet.onnx", "models/objdet.json", threads=6)
    for d in det.detect(img_bgr): print(d["label"], d["conf"], d["bbox"], d["pt"])
bbox = [x, y, w, h]（原图像素）；pt = 该类物体在桌面上的位置点（原图像素，按 objdet.json 的 place_point 由外框换算）。"""
import json

import cv2
import numpy as np


def letterbox(img, new_hw, color=114):
    """等比缩放 + 两侧均匀补边（与 ultralytics LetterBox(auto=False, center=True) 一致）。返回图、缩放比、(左, 上) 补边。"""
    h, w = img.shape[:2]
    nh, nw = new_hw
    r = min(nh / h, nw / w)
    uw, uh = int(round(w * r)), int(round(h * r))
    if (uw, uh) != (w, h):
        img = cv2.resize(img, (uw, uh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (nw - uw) / 2, (nh - uh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    if top or bottom or left or right:
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(color, color, color))
    return img, r, (left, top)


def nms(boxes, scores, iou_thr):
    """boxes: (N, 4) xyxy；返回保留的下标（按分数从高到低）。"""
    order = scores.argsort()[::-1]
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy0 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx1 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy1 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (xx1 - xx0).clip(0) * (yy1 - yy0).clip(0)
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return np.array(keep, int)


class Detector:
    def __init__(self, model_path, meta_path, threads=6):
        import onnxruntime as ort
        self.meta = json.load(open(meta_path, encoding="utf-8"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.hw = tuple(self.meta["input_hw"])
        self.names = self.meta["names"]
        nc = len(self.names)
        thr = self.meta.get("conf_thr", {})
        self.conf = np.array([thr.get(n, self.meta.get("conf_default", 0.25)) for n in self.names], np.float32)
        self.iou = float(self.meta.get("iou", 0.7))
        self.max_det = int(self.meta.get("max_det", 50))
        self.agnostic = bool(self.meta.get("agnostic_nms", False))
        pp = self.meta.get("place_point", {})
        self.pp = np.array([pp.get(n, [0.5, 0.5]) for n in self.names], np.float32).reshape(nc, 2)

    def raw(self, img_bgr):
        """预处理 + 推理，返回 (原始输出 (A, 4+nc), 缩放比, 补边)。"""
        im, r, pad = letterbox(img_bgr, self.hw)
        x = im[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: np.ascontiguousarray(x)})[0][0].T
        return out, r, pad

    def detect(self, img_bgr, conf=None):
        """conf：可选的统一置信度下限（覆盖 objdet.json 的阈值，评估时用）。
        NMS：objdet.json 的 agnostic_nms=true 时不分类别（同 ultralytics agnostic_nms=True，同一物体只留分数最高的一个类别），
        否则按类别分别做（同 ultralytics 默认）。"""
        out, r, (pl, pt) = self.raw(img_bgr)
        scores = out[:, 4:]
        cls = scores.argmax(1)
        sc = scores[np.arange(len(scores)), cls]
        thr = np.full_like(sc, conf) if conf is not None else self.conf[cls]
        m = sc > thr
        if not m.any():
            return []
        b, sc, cls = out[m, :4], sc[m], cls[m]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        # 类别感知 NMS 时按类别平移框，使不同类别互不抑制
        off = 0.0 if self.agnostic else cls[:, None] * 7680.0
        keep = nms(xyxy + off, sc, self.iou)[: self.max_det]
        H, W = img_bgr.shape[:2]
        res = []
        for i in keep:
            x0, y0, x1, y1 = xyxy[i]
            x0 = float(np.clip((x0 - pl) / r, 0, W)); x1 = float(np.clip((x1 - pl) / r, 0, W))
            y0 = float(np.clip((y0 - pt) / r, 0, H)); y1 = float(np.clip((y1 - pt) / r, 0, H))
            c = int(cls[i]); rx, ry = float(self.pp[c, 0]), float(self.pp[c, 1])
            res.append({"label": self.names[c], "conf": float(sc[i]), "bbox": [x0, y0, x1 - x0, y1 - y0],
                        "pt": [x0 + rx * (x1 - x0), y0 + ry * (y1 - y0)]})
        return res
