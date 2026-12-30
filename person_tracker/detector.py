import cv2
import numpy as np
import onnxruntime as ort
import config


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class OnnxPersonDetector:
    def __init__(
        self,
        onnx_path: str = "person_detector.onnx",
        conf_thresh: float = 0.5,
        iou_thresh: float = 0.45,
        use_cuda: bool = True,
    ):
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if use_cuda and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
        tensor = resized.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))  # HWC -> CHW
        return np.expand_dims(tensor, axis=0)     # (1, 3, H, W)

    def postprocess(self, raw_output: np.ndarray, orig_w: int, orig_h: int):
        preds = raw_output[0]  # (5, GRID_H, GRID_W)
        if config.MODEL_OUTPUT_IS_LOGITS:
            preds = _sigmoid(preds)
        else:
            preds = np.clip(preds, 0.0, 1.0)

        obj_map = preds[0]
        ys, xs = np.where(obj_map >= self.conf_thresh)

        boxes_xywh = []
        scores = []
        for cy, cx in zip(ys, xs):
            score = float(obj_map[cy, cx])
            dx = float(preds[1, cy, cx])
            dy = float(preds[2, cy, cx])
            bw = float(preds[3, cy, cx])
            bh = float(preds[4, cy, cx])

            xc = (cx + dx) / config.GRID_W
            yc = (cy + dy) / config.GRID_H

            w_px = bw * orig_w
            h_px = bh * orig_h
            x1_px = (xc - bw * 0.5) * orig_w
            y1_px = (yc - bh * 0.5) * orig_h

            boxes_xywh.append([x1_px, y1_px, w_px, h_px])
            scores.append(score)

        if not boxes_xywh:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, self.conf_thresh, self.iou_thresh)
        if len(indices) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        keep = np.array(indices).flatten()
        xyxy = []
        kept_scores = []
        for i in keep:
            x, y, w, h = boxes_xywh[i]
            x1 = float(np.clip(x, 0.0, orig_w))
            y1 = float(np.clip(y, 0.0, orig_h))
            x2 = float(np.clip(x + w, 0.0, orig_w))
            y2 = float(np.clip(y + h, 0.0, orig_h))
            xyxy.append([x1, y1, x2, y2])
            kept_scores.append(scores[i])

        return np.array(xyxy, dtype=np.float32), np.array(kept_scores, dtype=np.float32)

    def detect(self, frame_bgr: np.ndarray):
        orig_h, orig_w = frame_bgr.shape[:2]
        inp = self.preprocess(frame_bgr)
        raw_out = self.session.run([self.output_name], {self.input_name: inp})[0]
        return self.postprocess(raw_out, orig_w, orig_h)