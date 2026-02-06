# Evaluate trained model: accuracy by field.
# Usage: python scripts/evaluate.py [--data-dir data] [--checkpoint path]

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.field_ontology import id2label
from config.settings import CHECKPOINTS_DIR
from src.dataset.invoice_dataset import load_annotation
from src.model.classifier import InvoiceFieldClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    ann_dir = args.data_dir / "annotations"
    img_dir = args.data_dir / "images"
    pairs = []
    for ann_path in (ann_dir.glob("*.json") if ann_dir.exists() else []):
        base = ann_path.stem
        for ext in (".png", ".jpg", ".jpeg", ".pdf"):
            img_path = img_dir / f"{base}{ext}"
            if img_path.exists():
                pairs.append((img_path, ann_path))
                break

    if not pairs:
        print("No (image, annotation) pairs found.")
        sys.exit(1)

    ckpt = args.checkpoint
    if ckpt is None:
        latest_file = CHECKPOINTS_DIR / "latest"
        if latest_file.exists():
            ckpt = CHECKPOINTS_DIR / latest_file.read_text().strip()
    if ckpt is None or not Path(ckpt).exists():
        print("No checkpoint found. Train first or pass --checkpoint.")
        sys.exit(1)

    classifier = InvoiceFieldClassifier()
    classifier.from_pretrained(ckpt)

    correct_by_label = defaultdict(int)
    total_by_label = defaultdict(int)
    total_correct = 0
    total_tokens = 0

    for img_path, ann_path in pairs:
        from PIL import Image
        image = Image.open(img_path).convert("RGB")
        words, boxes, label_ids = load_annotation(ann_path)
        if not words:
            continue
        preds = classifier.predict(image, words, boxes, return_confidence=True)
        id2l = id2label()
        for i, p in enumerate(preds):
            if i >= len(label_ids):
                break
            true_id = label_ids[i]
            true_label = id2l.get(true_id, "O")
            pred_label = p["predicted_label"]
            total_tokens += 1
            total_by_label[true_label] += 1
            if pred_label == true_label:
                total_correct += 1
                correct_by_label[true_label] += 1

    overall_acc = total_correct / total_tokens if total_tokens else 0
    print(f"Overall token accuracy: {overall_acc:.2%} ({total_correct}/{total_tokens})")
    print("Per-field accuracy:")
    for label in sorted(total_by_label.keys(), key=lambda x: -total_by_label[x]):
        n = total_by_label[label]
        c = correct_by_label[label]
        print(f"  {label}: {c/n:.2%} ({c}/{n})")


if __name__ == "__main__":
    main()
