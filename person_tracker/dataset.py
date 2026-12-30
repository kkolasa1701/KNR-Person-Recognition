from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
import config


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_transforms(is_train: bool = True) -> A.Compose:
    ops = [A.Resize(config.IMG_HEIGHT, config.IMG_WIDTH)]
    if is_train:
        ops.extend([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
        ])
    return A.Compose(
        ops,
        bbox_params=A.BboxParams(
            format="albumentations",  # [x1, y1, x2, y2] znormalizowane [0, 1]
            label_fields=["class_labels"],
            min_visibility=0.3,
        ),
    )


def _read_yolo_person_boxes(label_path: Path, min_w: float = 0.03, min_h: float = 0.05):
    """Wczytuje etykiety YOLO (class_id xc yc w h), filtruje klasę 0 i zwraca bezpieczne [x1, y1, x2, y2]."""
    boxes = []
    if not label_path.exists():
        return boxes

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id != 0:  # 0 = person (w COCO / paczkach jednolasowych)
            continue

        xc, yc, w, h = map(float, parts[1:5])
        x1 = float(np.clip(xc - w / 2.0, 0.0, 1.0))
        y1 = float(np.clip(yc - h / 2.0, 0.0, 1.0))
        x2 = float(np.clip(xc + w / 2.0, 0.0, 1.0))
        y2 = float(np.clip(yc + h / 2.0, 0.0, 1.0))

        bw, bh = x2 - x1, y2 - y1
        if bw < min_w or bh < min_h:
            continue
        # Drobny zapas numeryczny dla albumentations
        if x1 >= 1.0 or y1 >= 1.0 or x2 <= 0.0 or y2 <= 0.0:
            continue
        boxes.append([x1, y1, x2, y2])
    return boxes


class YoloGridPersonDataset(Dataset):
    """
    Zwraca:
      - image:  float32 (3, IMG_HEIGHT, IMG_WIDTH), RGB w [0.0, 1.0]
      - target: float32 (5, GRID_H, GRID_W) -> [obj, dx, dy, w, h]
    """
    def __init__(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        is_train: bool = True,
        limit: int | None = None,
    ):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.transform = build_transforms(is_train=is_train)

        self.image_paths = sorted(
            p for p in self.images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        )
        if limit is not None:
            self.image_paths = self.image_paths[:limit]

        if not self.image_paths:
            raise FileNotFoundError(f"Brak zdjęć w {self.images_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        label_path = self.labels_dir / f"{img_path.stem}.txt"

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Nie udało się wczytać obrazu: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        boxes = _read_yolo_person_boxes(label_path)
        class_labels = [0] * len(boxes)

        augmented = self.transform(image=rgb, bboxes=boxes, class_labels=class_labels)
        img_aug = augmented["image"]
        boxes_aug = augmented["bboxes"]

        target = np.zeros((5, config.GRID_H, config.GRID_W), dtype=np.float32)
        best_area = np.zeros((config.GRID_H, config.GRID_W), dtype=np.float32)

        for x1, y1, x2, y2 in boxes_aug:
            x1, y1 = float(np.clip(x1, 0.0, 1.0)), float(np.clip(y1, 0.0, 1.0))
            x2, y2 = float(np.clip(x2, 0.0, 1.0)), float(np.clip(y2, 0.0, 1.0))
            w = x2 - x1
            h = y2 - y1
            if w <= 0.0 or h <= 0.0:
                continue

            xc = (x1 + x2) * 0.5
            yc = (y1 + y2) * 0.5

            gx = xc * config.GRID_W
            gy = yc * config.GRID_H
            cx = min(int(gx), config.GRID_W - 1)
            cy = min(int(gy), config.GRID_H - 1)

            area = w * h
            # Jeśli dwie osoby wpadną w tę samą komórkę, zachowujemy większą (bliższą)
            if area >= best_area[cy, cx]:
                best_area[cy, cx] = area
                target[0, cy, cx] = 1.0
                target[1, cy, cx] = np.clip(gx - cx, 0.0, 1.0)
                target[2, cy, cx] = np.clip(gy - cy, 0.0, 1.0)
                target[3, cy, cx] = w
                target[4, cy, cx] = h

        img_tensor = torch.from_numpy(img_aug).permute(2, 0, 1).contiguous().float() / 255.0
        target_tensor = torch.from_numpy(target)
        return img_tensor, target_tensor


def visualize_sample(img_tensor: torch.Tensor, target_tensor: torch.Tensor, win_name: str = "Sanity Check"):
    """Podgląd jednej próbki z DataLoadera z narysowaną zakodowaną siatką."""
    rgb = (img_tensor.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    h_img, w_img = bgr.shape[:2]

    t = target_tensor.numpy()
    for cy in range(config.GRID_H):
        for cx in range(config.GRID_W):
            if t[0, cy, cx] > 0.5:
                dx, dy, bw, bh = t[1:5, cy, cx]
                xc = (cx + dx) / config.GRID_W
                yc = (cy + dy) / config.GRID_H
                x1 = int((xc - bw / 2) * w_img)
                y1 = int((yc - bh / 2) * h_img)
                x2 = int((xc + bw / 2) * w_img)
                y2 = int((yc + bh / 2) * h_img)
                cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow(win_name, bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()

    ds = YoloGridPersonDataset(args.images, args.labels, is_train=True)
    for i in range(min(args.count, len(ds))):
        img_t, tgt_t = ds[i]
        print(f"Sample {i}: img={tuple(img_t.shape)}, target={tuple(tgt_t.shape)}, people={int(tgt_t[0].sum())}")
        visualize_sample(img_t, tgt_t)