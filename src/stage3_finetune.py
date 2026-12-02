"""Etapa III, Tarea B: ajuste fino de un codificador Transformer (solo train y dev).

Checkpoint: distilbert/distilbert-base-multilingual-cased con cabeza de
clasificación (AutoModelForSequenceClassification) y Trainer de Hugging Face.
Entrada X: texto original de la reseña. Salida y: negative/positive (mismo
mapeo que la Etapa II: rating=0 -> negative, rating=1 -> positive). El rating
se conserva como metadato y nunca entra al modelo.

Se comparan configuraciones que solo cambian tasa de aprendizaje y épocas;
lote, semilla, longitud máxima y el resto quedan fijos. Cada una se entrena
con train y se evalúa en dev; la seleccionada es la de mayor macro-F1 en dev
(empate: menos épocas). Test NO se toca aquí (ver stage3_final.py).

Uso:
    python main.py finetune                 # FT01, FT02 y FT03
    python main.py finetune --only FT01     # una sola configuración
    python main.py finetune --lengths       # solo estadísticas de longitud en tokens
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stage3_common import (FINAL_LOCK, FT_CHECKPOINT, FT_DIR, FT_RUNS, LABEL2ID, LABELS, SEED, STAGE3,  # noqa: E402
                           clean, environment, load_splits, save_json, set_seed)

MAX_LENGTH = 256          # las reseñas más largas se truncan; token_lengths.tsv reporta cuántas
BATCH_SIZE = 16
EXPERIMENTS = {           # solo cambian learning_rate y epochs
    "FT01": {"learning_rate": 2e-5, "epochs": 2},
    "FT02": {"learning_rate": 3e-5, "epochs": 3},
    "FT03": {"learning_rate": 3e-5, "epochs": 5},
}
COMMON = {"weight_decay": 0.01, "warmup_ratio": 0.1, "lr_scheduler_type": "linear", "optimizer": "AdamW (Trainer)",
          "padding": "dinámico por lote (DataCollatorWithPadding)", "truncation": "derecha, max_length tokens"}


def scores(y_true, y_pred):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_precision": float(np.mean(p)), "macro_recall": float(np.mean(r)),
            "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
            **{f"precision_{c}": p[i] for i, c in enumerate(LABELS)},
            **{f"recall_{c}": r[i] for i, c in enumerate(LABELS)},
            **{f"f1_{c}": f[i] for i, c in enumerate(LABELS)},
            **{f"support_{c}": int(s[i]) for i, c in enumerate(LABELS)},
            "cm_tn": int(cm[0, 0]), "cm_fp": int(cm[0, 1]), "cm_fn": int(cm[1, 0]), "cm_tp": int(cm[1, 1])}


def make_dataset(frame, tokenizer):
    import torch

    class ReviewDataset(torch.utils.data.Dataset):
        def __init__(self, texts, labels):
            self.enc = tokenizer(texts, truncation=True, max_length=MAX_LENGTH)
            self.labels = labels

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[i])
            return item

        def __len__(self):
            return len(self.labels)

    return ReviewDataset(frame.review.map(clean).tolist(), frame.label.map(LABEL2ID).tolist())


def length_stats(splits, tokenizer):
    rows = []
    for s, frame in splits.items():
        n = np.array([len(tokenizer(clean(t))["input_ids"]) for t in frame.review])
        rows.append({"split": s, "docs": len(n), "mean_tokens": round(n.mean(), 1), "median_tokens": int(np.median(n)),
                     "p90_tokens": int(np.percentile(n, 90)), "max_tokens": int(n.max()),
                     f"truncated_at_{MAX_LENGTH}": int((n > MAX_LENGTH).sum()),
                     f"truncated_pct": round(100 * (n > MAX_LENGTH).mean(), 1)})
    return pd.DataFrame(rows)


def predict(model, tokenizer, texts, batch_size=32):
    """Probabilidades de cada clase para una lista de textos."""
    import torch
    model.eval()
    device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer([clean(t) for t in texts[i:i + batch_size]], truncation=True, max_length=MAX_LENGTH,
                            padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
    return np.vstack(out)


def train_one(exp_id, cfg, splits, tokenizer):
    from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer,
                              TrainingArguments)
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        FT_CHECKPOINT, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    out_dir = FT_RUNS / exp_id
    total_steps = math.ceil(len(splits["train"]) / BATCH_SIZE) * cfg["epochs"]
    args = TrainingArguments(
        output_dir=str(out_dir / "trainer"), num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=32,
        weight_decay=COMMON["weight_decay"], warmup_steps=math.ceil(COMMON["warmup_ratio"] * total_steps),
        lr_scheduler_type=COMMON["lr_scheduler_type"], seed=SEED, data_seed=SEED,
        eval_strategy="epoch", save_strategy="no", logging_strategy="epoch", report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=make_dataset(splits["train"], tokenizer),
                      eval_dataset=make_dataset(splits["dev"], tokenizer),
                      data_collator=DataCollatorWithPadding(tokenizer))
    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start
    dev = splits["dev"]
    proba = predict(model, tokenizer, dev.review.tolist())
    pred = [LABELS[i] for i in proba.argmax(1)]
    m = scores(dev.label.tolist(), pred)
    model.save_pretrained(out_dir / "model")
    tokenizer.save_pretrained(out_dir / "model")
    history = [{k: v for k, v in h.items()} for h in trainer.state.log_history]
    pd.DataFrame({"document_id": dev.document_id, "gold_label": dev.label, "predicted_label": pred,
                  "prob_positive": proba[:, 1].round(6), "split": "dev", "experiment_id": exp_id}).to_csv(
        STAGE3 / f"dev_predictions_{exp_id}.tsv", sep="\t", index=False)
    return m, seconds, history


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=list(EXPERIMENTS))
    ap.add_argument("--lengths", action="store_true")
    args = ap.parse_args()
    if FINAL_LOCK.exists():
        sys.exit(f"Test ya se evaluó ({FINAL_LOCK}). Volver a seleccionar después de ver test no es válido.")
    from transformers import AutoTokenizer
    set_seed(SEED)
    STAGE3.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(FT_CHECKPOINT)
    lengths = length_stats(splits, tokenizer)
    lengths.to_csv(STAGE3 / "token_lengths.tsv", sep="\t", index=False)
    print(f"Longitud en tokens ({FT_CHECKPOINT}):\n{lengths.to_string(index=False)}\n")
    if args.lengths:
        return

    log_file = STAGE3 / "fine_tuning_experiments.tsv"
    old = pd.read_csv(log_file, sep="\t", dtype={"experiment_id": str}) if log_file.exists() else pd.DataFrame()
    rows, details = {r.experiment_id: r._asdict() for r in old.itertuples(index=False)}, {}
    if (STAGE3 / "fine_tuning_details.json").exists():
        details = json.loads((STAGE3 / "fine_tuning_details.json").read_text(encoding="utf-8"))
    for exp_id, cfg in EXPERIMENTS.items():
        if args.only and exp_id != args.only:
            continue
        print(f"== {exp_id}: lr={cfg['learning_rate']} epochs={cfg['epochs']} batch={BATCH_SIZE} "
              f"max_length={MAX_LENGTH} seed={SEED}")
        m, seconds, history = train_one(exp_id, cfg, splits, tokenizer)
        print(f"   dev macro-F1 = {m['macro_f1']:.4f}  accuracy = {m['accuracy']:.4f}  ({seconds / 60:.1f} min)")
        rows[exp_id] = {"experiment_id": exp_id, "checkpoint": FT_CHECKPOINT, "max_length": MAX_LENGTH,
                        "learning_rate": cfg["learning_rate"], "epochs": cfg["epochs"], "batch_size": BATCH_SIZE,
                        "seed": SEED, "dev_accuracy": round(m["accuracy"], 6),
                        "dev_macro_precision": round(m["macro_precision"], 6),
                        "dev_macro_recall": round(m["macro_recall"], 6), "dev_macro_f1": round(m["macro_f1"], 6),
                        "train_seconds": round(seconds, 1), "selected": False}
        details[exp_id] = {"dev_metrics": m, "log_history": history, **COMMON}

    table = pd.DataFrame(rows.values())
    table["selected"] = False
    best = table.sort_values(["dev_macro_f1", "epochs"], ascending=[False, True]).iloc[0].experiment_id
    table.loc[table.experiment_id == best, "selected"] = True
    cols = ["experiment_id", "checkpoint", "max_length", "learning_rate", "epochs", "batch_size", "seed",
            "dev_macro_f1", "selected", "dev_accuracy", "dev_macro_precision", "dev_macro_recall", "train_seconds"]
    table[cols].to_csv(log_file, sep="\t", index=False)
    save_json({**details, "environment": environment()}, STAGE3 / "fine_tuning_details.json")

    # El checkpoint seleccionado (entrenado solo con train) se conserva tal cual para test.
    if FT_DIR.exists():
        shutil.rmtree(FT_DIR)
    shutil.copytree(FT_RUNS / best / "model", FT_DIR)
    save_json({"experiment_id": best, "checkpoint": FT_CHECKPOINT, "trained_on": "train",
               "selection": "mayor macro-F1 en dev (empate: menos épocas)",
               "protocol": "se conserva el checkpoint seleccionado (sin reentrenar con dev) y se evalúa test una vez",
               "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "seed": SEED,
               **EXPERIMENTS[best], "labels": LABELS}, FT_DIR / "selection.json")
    print("\n" + table[cols].to_string(index=False))
    print(f"\nSeleccionado: {best}. Checkpoint copiado a {FT_DIR}")
    print("Siguiente paso (una sola vez): python main.py finetune-test")


if __name__ == "__main__":
    main()
