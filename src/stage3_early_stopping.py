"""Etapa III, Tarea B: ajuste fino con parada temprana (sugerencia del profesor).

Se entrena el mismo checkpoint con la misma configuración que FT03 (lr 3e-5,
lote 16, max_length 256, semilla 42), pero con hasta MAX_EPOCHS épocas. Al
final de CADA época se mide macro-F1 en dev; si en PATIENCE épocas seguidas no
mejora, el entrenamiento se detiene y se recupera el checkpoint de la mejor
época (EarlyStoppingCallback + load_best_model_at_end de Hugging Face).
Solo se usan train y dev; este script no toca test.

Genera:
    data/stage3/early_stopping_epochs.tsv     una fila por época: pérdidas, accuracy y macro-F1 en dev
    data/stage3/early_stopping_summary.json   época elegida, épocas corridas, tiempo, entorno
    data/stage3/dev_predictions_FT04.tsv      predicciones en dev del mejor checkpoint
    models/stage3/finetuned_ft04/             checkpoint de la mejor época (no se sube a GitHub)

Uso:
    python main.py early-stopping
    python main.py early-stopping --test --second-test   # SOLO con autorización: segunda evaluación en test
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stage3_common import (FT_CHECKPOINT, LABEL2ID, LABELS, MODELS3, SEED, STAGE2_PRED, STAGE3,  # noqa: E402
                           environment, load_splits, save_json, set_seed)
from stage3_finetune import BATCH_SIZE, COMMON, MAX_LENGTH, make_dataset, predict, scores  # noqa: E402

EXP_ID = "FT04"
LEARNING_RATE = 3e-5
MAX_EPOCHS = 10
PATIENCE = 2          # épocas seguidas sin mejora en dev macro-F1 antes de detener
THRESHOLD = 0.0       # cualquier mejora cuenta como mejora
OUT_DIR = MODELS3 / "finetuned_ft04"
SUMMARY = STAGE3 / "early_stopping_summary.json"
TEST_LOCK = STAGE3 / "final_test_ft04_done.json"


def compute_metrics(pred):
    from sklearn.metrics import accuracy_score, f1_score
    y = pred.label_ids
    p = pred.predictions.argmax(-1)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro")}


def train():
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments)
    set_seed(SEED)
    STAGE3.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    tok = AutoTokenizer.from_pretrained(FT_CHECKPOINT)
    model = AutoModelForSequenceClassification.from_pretrained(
        FT_CHECKPOINT, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    total_steps = math.ceil(len(splits["train"]) / BATCH_SIZE) * MAX_EPOCHS
    run_dir = MODELS3 / "runs" / EXP_ID
    args = TrainingArguments(
        output_dir=str(run_dir), num_train_epochs=MAX_EPOCHS, learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=32,
        weight_decay=COMMON["weight_decay"], warmup_steps=math.ceil(COMMON["warmup_ratio"] * total_steps),
        lr_scheduler_type=COMMON["lr_scheduler_type"], seed=SEED, data_seed=SEED,
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=make_dataset(splits["train"], tok),
                      eval_dataset=make_dataset(splits["dev"], tok), data_collator=DataCollatorWithPadding(tok),
                      compute_metrics=compute_metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE,
                                                       early_stopping_threshold=THRESHOLD)])
    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start

    # Tabla por época
    train_loss = {round(h["epoch"]): h["loss"] for h in trainer.state.log_history if "loss" in h}
    rows = [{"epoch": round(h["epoch"]), "train_loss": train_loss.get(round(h["epoch"])),
             "dev_loss": h["eval_loss"], "dev_accuracy": h["eval_accuracy"], "dev_macro_f1": h["eval_macro_f1"]}
            for h in trainer.state.log_history if "eval_macro_f1" in h]
    epochs = pd.DataFrame(rows)
    best_epoch = int(epochs.loc[epochs.dev_macro_f1.idxmax(), "epoch"])  # la primera con el máximo
    epochs["best"] = epochs.epoch == best_epoch
    epochs["improves"] = epochs.dev_macro_f1 > epochs.dev_macro_f1.cummax().shift(1).fillna(-1) + THRESHOLD
    epochs.to_csv(STAGE3 / "early_stopping_epochs.tsv", sep="\t", index=False, float_format="%.6f")

    # Mejor checkpoint (ya cargado por load_best_model_at_end): se verifica en dev y se guarda
    dev = splits["dev"]
    proba = predict(trainer.model, tok, dev.review.tolist())
    pred = [LABELS[i] for i in proba.argmax(1)]
    m = scores(dev.label.tolist(), pred)
    pd.DataFrame({"document_id": dev.document_id, "gold_label": dev.label, "predicted_label": pred,
                  "prob_positive": proba[:, 1].round(6), "split": "dev", "experiment_id": EXP_ID}).to_csv(
        STAGE3 / f"dev_predictions_{EXP_ID}.tsv", sep="\t", index=False)
    trainer.model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    ran = int(epochs.epoch.max())
    summary = {"experiment_id": EXP_ID, "checkpoint": FT_CHECKPOINT, "learning_rate": LEARNING_RATE,
               "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "threshold": THRESHOLD,
               "monitor": "dev macro-F1 al final de cada época", "epochs_run": ran,
               "stopped_early": ran < MAX_EPOCHS, "best_epoch": best_epoch, "dev_metrics_best": m,
               "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH, "seed": SEED, "train_seconds": round(seconds, 1),
               "note": "El programa de learning rate (calentamiento 10 % y decaimiento lineal) se calcula para "
                       f"{MAX_EPOCHS} épocas; la parada temprana corta antes.", "environment": environment()}
    save_json(summary, SUMMARY)

    pd.set_option("display.width", 160)
    print(epochs.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nÉpocas corridas: {ran} de {MAX_EPOCHS}"
          f"{' (parada temprana)' if ran < MAX_EPOCHS else ''}. Mejor época: {best_epoch}.")
    print(f"Dev con el mejor checkpoint: macro-F1 = {m['macro_f1']:.4f}, accuracy = {m['accuracy']:.4f} "
          f"({seconds / 60:.1f} min). FT03 (5 épocas fijas) tuvo 0.7295 en dev.")


def second_test():
    """Segunda evaluación en test: SOLO si el profesor la autoriza. Queda registrada aparte."""
    if TEST_LOCK.exists():
        sys.exit(f"FT04 ya se evaluó en test: {TEST_LOCK.read_text(encoding='utf-8')}")
    if not (OUT_DIR / "config.json").exists():
        sys.exit("No hay checkpoint de FT04. Corre antes: python main.py early-stopping")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(OUT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(OUT_DIR).to(device)
    test = load_splits()["test"]
    proba = predict(model, tok, test.review.tolist())
    pred = [LABELS[i] for i in proba.argmax(1)]
    save_json({"experiment_id": EXP_ID, "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "note": "segunda evaluación en test (FT03 fue la primera), autorizada por el profesor",
               "environment": environment()}, TEST_LOCK)
    m = scores(test.label.tolist(), pred)
    pd.DataFrame({"document_id": test.document_id, "gold_label": test.label, "predicted_label": pred,
                  "split": "test", "model": "Fine-tuned (early stopping)", "experiment_id": EXP_ID,
                  "prob_positive": proba[:, 1].round(6)}).to_csv(
        STAGE3 / "classification_predictions_FT04.tsv", sep="\t", index=False)
    pd.DataFrame([{"experiment_id": EXP_ID, "model": "Fine-tuned (early stopping)", "split": "test", **m}]).to_csv(
        STAGE3 / "classification_metrics_FT04.tsv", sep="\t", index=False, float_format="%.6f")
    s2 = pd.read_csv(STAGE2_PRED, sep="\t", dtype=str)
    s2 = s2[s2.split == "test"].set_index("document_id").predicted_label
    ft03 = pd.read_csv(STAGE3 / "classification_predictions.tsv", sep="\t", dtype=str).set_index("document_id")
    ok4 = np.array(pred) == test.label.values
    ok3 = ft03.loc[test.document_id, "predicted_label"].values == test.label.values
    ok2 = s2.loc[test.document_id].values == test.label.values
    print(f"FT04 en test: macro-F1 = {m['macro_f1']:.4f}, accuracy = {m['accuracy']:.4f}")
    print(f"Aciertos en test: FT04 {ok4.sum()}, FT03 {ok3.sum()}, LinearSVC {ok2.sum()} (de {len(test)})")
    print(f"FT04 contra LinearSVC: corrige {(ok4 & ~ok2).sum()}, empeora {(~ok4 & ok2).sum()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="segunda evaluación en test (requiere --second-test)")
    ap.add_argument("--second-test", action="store_true", help="confirma que el profesor autorizó usar test otra vez")
    a = ap.parse_args()
    if a.test:
        if not a.second_test:
            sys.exit("Test ya se usó con FT03. Para evaluar FT04 en test se necesita la autorización del profesor "
                     "y la bandera --second-test.")
        second_test()
    else:
        train()


if __name__ == "__main__":
    main()
