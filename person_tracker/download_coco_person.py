import argparse
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

LABELS_ZIP_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
COCO_IMG_BASE = "http://images.cocodataset.org"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def download_file(url: str, dest: Path, timeout: int = 30) -> None:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100.0 / total
                    print(f"\rPobieranie {dest.name}: {pct:5.1f}% ({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)", end="", flush=True)
        print()
        tmp.replace(dest)


def collect_split_candidates(zf: zipfile.ZipFile, split_name: str):
    """
    Skanuje etykiety ze splitu ('train2017' lub 'val2017') bez rozpakowywania na dysk.
    Zwraca:
      - pos_items: [(stem, label_text)] z co najmniej jedną wyraźną osobą (klasa 0)
      - neg_items: [(stem, "")] z zerową liczbą osób (czyste tło)
    """
    prefix_token = f"labels/{split_name}/"
    pos_items = []
    neg_items = []

    for name in zf.namelist():
        if not name.endswith(".txt") or prefix_token not in name:
            continue

        stem = Path(name).stem
        text = zf.read(name).decode("utf-8", errors="ignore")

        person_lines = []
        has_clear_person = False

        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(float(parts[0]))
                if cls_id != 0:
                    continue
                xc, yc, w, h = map(float, parts[1:5])
            except ValueError:
                continue

            person_lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            if w >= 0.04 and h >= 0.08:
                has_clear_person = True

        if has_clear_person:
            pos_items.append((stem, "\n".join(person_lines)))
        elif len(person_lines) == 0:
            neg_items.append((stem, ""))
        # Kadry wyłącznie z mikroskopijnymi ludźmi w tle celowo pomijamy

    return pos_items, neg_items


def fetch_one_image(coco_split: str, stem: str, label_text: str, img_dir: Path, lbl_dir: Path, retries: int = 3) -> bool:
    img_path = img_dir / f"{stem}.jpg"
    lbl_path = lbl_dir / f"{stem}.txt"

    if img_path.exists() and img_path.stat().st_size > 1024:
        if not lbl_path.exists():
            lbl_path.write_text(label_text, encoding="utf-8")
        return True

    url = f"{COCO_IMG_BASE}/{coco_split}/{stem}.jpg"
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            # Sprawdzenie nagłówka JPEG, żeby nie zapisać pustej odpowiedzi / HTML
            if len(data) > 1024 and data[:2] == b"\xff\xd8":
                img_path.write_bytes(data)
                lbl_path.write_text(label_text, encoding="utf-8")
                return True
        except Exception:
            pass
    return False


def build_split(
    zf: zipfile.ZipFile,
    coco_split: str,
    out_split_dir: Path,
    total_count: int,
    neg_ratio: float,
    rng: random.Random,
    workers: int,
):
    print(f"\n[{coco_split}] Skanowanie etykiet w archiwum...")
    pos_items, neg_items = collect_split_candidates(zf, coco_split)
    print(f"[{coco_split}] Dostępne: {len(pos_items)} z ludźmi, {len(neg_items)} czystego tła")

    n_neg = min(int(total_count * neg_ratio), len(neg_items))
    n_pos = min(total_count - n_neg, len(pos_items))

    selected = rng.sample(pos_items, n_pos) + rng.sample(neg_items, n_neg)
    rng.shuffle(selected)

    img_dir = out_split_dir / "images"
    lbl_dir = out_split_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{coco_split}] Pobieranie {len(selected)} zdjęć ({n_pos} z ludźmi + {n_neg} tła) w {workers} wątkach...")
    ok = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [
            ex.submit(fetch_one_image, coco_split, stem, lbl, img_dir, lbl_dir)
            for stem, lbl in selected
        ]
        total = len(futures)
        for i, fut in enumerate(as_completed(futures), 1):
            if fut.result():
                ok += 1
            else:
                failed += 1
            if i % 100 == 0 or i == total:
                print(f"\r[{coco_split}] Postęp: {i}/{total} | OK: {ok} | Błędy: {failed}", end="", flush=True)
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="../data/coco_person")
    parser.add_argument("--train-total", type=int, default=6000)
    parser.add_argument("--val-total", type=int, default=1000)
    parser.add_argument("--neg-ratio", type=float, default=0.12, help="Udział pustych zdjęć tła (domyślnie 12%)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "coco2017labels.zip"

    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        download_file(LABELS_ZIP_URL, zip_path)
    else:
        print(f"Używam istniejącego archiwum etykiet: {zip_path}")

    rng = random.Random(args.seed)
    with zipfile.ZipFile(zip_path, "r") as zf:
        build_split(zf, "train2017", out_dir / "train", args.train_total, args.neg_ratio, rng, args.workers)
        build_split(zf, "val2017", out_dir / "val", args.val_total, args.neg_ratio, rng, args.workers)

    print(f"\nGotowe! Dataset zapisany w: {out_dir.resolve()}")


if __name__ == "__main__":
    main()