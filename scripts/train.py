"""
Fine-tune LayoutLMv3 for invoice token classification.
Accepts labeled annotations, versioned checkpoints, tracks accuracy by field.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from transformers import (
    LayoutLMv3ForTokenClassification,
    LayoutLMv3Processor,
    TrainingArguments,
    Trainer,
)
from config.field_ontology import num_labels
from config.settings import (
    MODEL_NAME,
    MAX_SEQ_LENGTH,
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    CHECKPOINTS_DIR,
)


def collect_annotation_pairs(data_dir: Path) -> list[tuple[Path, Path]]:
    """Collect (pdf/image_path, annotation_path). Looks for PDFs in annotations and images; pairs with same-stem JSON in annotations."""
    pairs = []
    ann_dir = data_dir / "annotations"
    img_dir = data_dir / "images"
    if not ann_dir.exists():
        return pairs
    # 1) For each JSON in annotations, find matching PDF/image in images or annotations
    for ann_path in ann_dir.glob("*.json"):
        base = ann_path.stem
        for ext in (".pdf", ".png", ".jpg", ".jpeg"):
            for folder in (img_dir, ann_dir):
                if folder.exists():
                    candidate = folder / f"{base}{ext}"
                    if candidate.exists():
                        pairs.append((candidate, ann_path))
                        break
            else:
                continue
            break
    # 2) For each PDF in annotations without JSON, skip (or use after generate_annotation_templates)
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Data directory (annotations + images)")
    parser.add_argument("--output-dir", type=Path, default=CHECKPOINTS_DIR, help="Checkpoint output directory")
    parser.add_argument("--model-name", type=str, default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-length", type=int, default=MAX_SEQ_LENGTH)
    args = parser.parse_args()

    pairs = collect_annotation_pairs(args.data_dir)
    if not pairs:
        print("No (image, annotation) pairs found. Add JSON under data/annotations/ and images under data/images/.")
        sys.exit(1)

    processor = LayoutLMv3Processor.from_pretrained(args.model_name, apply_ocr=False)
    from src.dataset.invoice_dataset import InvoiceTokenDataset
    image_paths = [p[0] for p in pairs]
    ann_paths = [p[1] for p in pairs]
    train_dataset = InvoiceTokenDataset(image_paths, ann_paths, processor, max_length=args.max_length)

    model = LayoutLMv3ForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels(),
    )
    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "runs"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    trainer.train()
    version = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    ckpt_dir = args.output_dir / f"invoice_layoutlmv3_{version}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    processor.save_pretrained(ckpt_dir)
    (args.output_dir / "latest").write_text(ckpt_dir.name)
    print(f"Saved checkpoint: {ckpt_dir}")
    print("Updated 'latest' pointer.")


if __name__ == "__main__":
    main()
