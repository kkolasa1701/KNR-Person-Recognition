import time
import cv2
import numpy as np
import supervision as sv
from detector import OnnxPersonDetector


class TargetLockTracker:
    """Blokuje się na jednej osobie (ID) i ignoruje inne wchodzące w kadr."""
    def __init__(self, timeout_sec: float = 2.0):
        self.tracker = sv.ByteTrack()
        self.timeout_sec = timeout_sec
        self.locked_id: int | None = None
        self.last_seen_time: float = 0.0

    def reset_lock(self):
        self.locked_id = None
        self.last_seen_time = 0.0

    def update(self, boxes_xyxy: np.ndarray, scores: np.ndarray, frame_width: int):
        """
        Zwraca słownik:
          - locked_id: int | None
          - is_visible: bool (True jeśli cel jest widoczny w bieżącej klatce)
          - target_box: np.ndarray [x1, y1, x2, y2] | None
          - all_tracked: sv.Detections (do wizualizacji)
        """
        now = time.monotonic()

        if len(boxes_xyxy) == 0:
            detections = sv.Detections.empty()
        else:
            detections = sv.Detections(
                xyxy=boxes_xyxy,
                confidence=scores,
                class_id=np.zeros(len(scores), dtype=int),
            )

        tracked = self.tracker.update_with_detections(detections)

        has_tracks = tracked.tracker_id is not None and len(tracked.tracker_id) > 0
        if self.locked_id is not None and has_tracks:
            matches = np.where(tracked.tracker_id == self.locked_id)[0]
            if len(matches) > 0:
                idx = int(matches[0])
                self.last_seen_time = now
                return {
                    "locked_id": self.locked_id,
                    "is_visible": True,
                    "target_box": tracked.xyxy[idx],
                    "all_tracked": tracked,
                }

        # Cel chwilowo zasłonięty -> nie przełączamy się na przechodniów przed timeoutem
        if self.locked_id is not None and (now - self.last_seen_time) < self.timeout_sec:
            return {
                "locked_id": self.locked_id,
                "is_visible": False,
                "target_box": None,
                "all_tracked": tracked,
            }

        # Brak aktywnej blokady lub timeout -> wybieramy osobę najbliżej środka kadru
        self.locked_id = None
        if has_tracks:
            centers_x = (tracked.xyxy[:, 0] + tracked.xyxy[:, 2]) * 0.5
            best_idx = int(np.argmin(np.abs(centers_x - frame_width * 0.5)))
            self.locked_id = int(tracked.tracker_id[best_idx])
            self.last_seen_time = now
            return {
                "locked_id": self.locked_id,
                "is_visible": True,
                "target_box": tracked.xyxy[best_idx],
                "all_tracked": tracked,
            }

        return {
            "locked_id": None,
            "is_visible": False,
            "target_box": None,
            "all_tracked": tracked,
        }


def run_webcam_demo(onnx_path: str = "person_detector.onnx", camera_idx: int = 0):
    detector = OnnxPersonDetector(onnx_path=onnx_path, conf_thresh=0.45)
    lock_tracker = TargetLockTracker(timeout_sec=2.0)

    cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_idx)

    print("Sterowanie: 'r' = reset blokady celu, 'q' = wyjście")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        boxes, scores = detector.detect(frame)
        res = lock_tracker.update(boxes, scores, frame_width=w)

        tracked = res["all_tracked"]
        if tracked.tracker_id is not None:
            for box, tid in zip(tracked.xyxy, tracked.tracker_id):
                x1, y1, x2, y2 = map(int, box)
                is_target = (int(tid) == res["locked_id"])
                color = (0, 255, 0) if is_target else (140, 140, 140)
                thickness = 3 if is_target else 1
                label = f"TARGET #{tid}" if is_target else f"person #{tid}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if res["is_visible"] and res["target_box"] is not None:
            x1, y1, x2, y2 = res["target_box"]
            cx = int((x1 + x2) * 0.5)
            err_norm = (cx - w * 0.5) / (w * 0.5)  # [-1.0 .. +1.0]
            cv2.putText(frame, f"error_x={err_norm:+.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        elif res["locked_id"] is not None:
            cv2.putText(frame, f"TARGET #{res['locked_id']} LOST (holding)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        cv2.imshow("KNR Target Lock Demo", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            lock_tracker.reset_lock()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam_demo()