"""物体识别用的 CLIP ViT-B/32 图像编码器（ONNX，CPU，onnxruntime），只依赖 numpy / OpenCV：
裁图的 512 维特征，和物体库里教过的样本比相似度（看图认物）。
模型文件放在 <LAB>/models/，由 export/export_clip.py 在 Mac 上导出。"""
import os

import cv2
import numpy as np

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


class Vision:
    def __init__(self, model_dir, threads=8):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.clip = ort.InferenceSession(os.path.join(model_dir, "clip_vitb32_image.onnx"), so, providers=["CPUExecutionProvider"])

    # ---------------------------------------------------------------- CLIP 图像特征
    def embed(self, img, bbox, pad=6):
        """img: BGR；bbox: [x, y, w, h]。外扩 pad 像素裁图、灰边补成正方形、缩到 224，返回单位长度的 512 维特征。"""
        x, y, w, h = [int(v) for v in bbox]
        H, W = img.shape[:2]
        crop = img[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)]
        return self.embed_crop(crop)

    def embed_crop(self, crop):
        ch, cw = crop.shape[:2]
        s = max(ch, cw)
        sq = np.full((s, s, 3), 128, np.uint8)
        sq[(s - ch) // 2:(s - ch) // 2 + ch, (s - cw) // 2:(s - cw) // 2 + cw] = crop
        rgb = cv2.resize(sq, (224, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1].astype(np.float32) / 255.0
        x = ((rgb - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1)[None].astype(np.float32)
        e = self.clip.run(None, {self.clip.get_inputs()[0].name: x})[0][0]
        return e / max(np.linalg.norm(e), 1e-9)
