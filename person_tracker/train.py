import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader

import config
from dataset import YoloGridPersonDataset
from loss import GridDetectionLoss
from model_adapter import FallbackGridNet, ModelAdapter


def build_model() -> torch.nn.Module:
    # from model import HubertNet
    # return ModelAdapter(HubertNet())
    return ModelAdapter(FallbackGridNet(pretrained=True))


def run_epoch(model, loader, criterion, optimizer, scaler, device, is_train: bool) -> float:
    model.train(is_train)
    use_cuda = device.type == "cuda"
    total_loss = 0.0
    num_batches = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast("cuda", enabled=use_cuda):
                preds = model(images)
            # Loss zawsze w float32 — stabilniejsze BCE/SmoothL1 niezależnie od flagi logits
            loss = criterion(preds.float(), targets.float())

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(num_batches, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-images", required=True)
    parser.add_argument("--train-labels", required=True)
    parser.add_argument("--val-images", default=None)
    parser.add_argument("--val-labels", default=None)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--out", default="best_model.pt")
    parser.add_argument("--overfit-n", type=int, default=None, help="Np. 16 do szybkiego testu przeuczenia")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    is_overfit = args.overfit_n is not None
    train_ds = YoloGridPersonDataset(
        args.train_images,
        args.train_labels,
        is_train=not is_overfit,
        limit=args.overfit_n,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=0 if is_overfit else args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = None
    if not is_overfit and args.val_images and args.val_labels:
        val_ds = YoloGridPersonDataset(args.val_images, args.val_labels, is_train=False)
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    model = build_model().to(device)
    criterion = GridDetectionLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_loss = float("inf")
    out_path = Path(args.out)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, scaler, device, is_train=True)
        if val_loader is not None:
            val_loss = run_epoch(model, val_loader, criterion, optimizer, scaler, device, is_train=False)
            metric = val_loss
            print(f"[{epoch:03d}/{args.epochs}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")
        else:
            metric = train_loss
            print(f"[{epoch:03d}/{args.epochs}] train_loss={train_loss:.4f}")

        if metric < best_loss:
            best_loss = metric
            torch.save(model.state_dict(), out_path)

    print(f"Zapisano najlepsze wagi ({best_loss:.4f}) -> {out_path}")


if __name__ == "__main__":
    main()