"""Etapa III, Tarea B: evaluación ÚNICA en test del checkpoint seleccionado en dev.

Carga models/stage3/finetuned (entrenado con train, elegido por macro-F1 en dev),
predice test una sola vez y lo compara con el mejor clasificador tradicional de
la Etapa II (LinearSVC C014) sobre la MISMA partición de test.

Genera en data/stage3/:
    classification_predictions.tsv   predicciones de test del modelo seleccionado
    classification_metrics.tsv       dev del seleccionado + test (y Etapa II como referencia)
    classification_comparison.tsv    Etapa II mejor vs. ajuste fino, dev y test (tabla B1)
    test_errors.tsv                  errores en test con texto, longitud y predicción de la Etapa II
    test_changes.tsv                 documentos donde el ajuste fino corrige o empeora a la Etapa II
    final_test_done.json             candado: test ya se usó

Uso:
    python main.py finetune-test
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stage3_common import (FINAL_LOCK, FT_DIR, LABELS, STAGE2_METRICS, STAGE2_PRED, STAGE3,  # noqa: E402
                           clean, environment, load_splits, save_json, set_seed)
from stage3_finetune import MAX_LENGTH, predict, scores  # noqa: E402

KEEP = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "f1_negative", "f1_positive",
        "cm_tn", "cm_fp", "cm_fn", "cm_tp"]


def main():
    if FINAL_LOCK.exists():
        sys.exit(f"Test ya se evaluó: {FINAL_LOCK.read_text(encoding='utf-8')}")
    sel_file = FT_DIR / "selection.json"
    if not sel_file.exists():
        sys.exit("No hay checkpoint seleccionado. Corre antes: python main.py finetune")
    sel = json.loads(sel_file.read_text(encoding="utf-8"))
    exp = sel["experiment_id"]
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(FT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(FT_DIR).to(device)
    splits = load_splits()
    test = splits["test"]

    start = time.perf_counter()
    proba = predict(model, tok, test.review.tolist())
    seconds = time.perf_counter() - start
    pred = [LABELS[i] for i in proba.argmax(1)]
    FINAL_LOCK.parent.mkdir(parents=True, exist_ok=True)
    save_json({"experiment_id": exp, "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "test_docs": len(test), "inference_seconds": round(seconds, 2), "environment": environment()},
              FINAL_LOCK)

    preds = pd.DataFrame({"document_id": test.document_id, "gold_label": test.label, "predicted_label": pred,
                          "split": "test", "model": "Fine-tuned", "experiment_id": exp,
                          "prob_positive": proba[:, 1].round(6)})
    preds.to_csv(STAGE3 / "classification_predictions.tsv", sep="\t", index=False)

    dev_pred = pd.read_csv(STAGE3 / f"dev_predictions_{exp}.tsv", sep="\t", dtype=str)
    rows = [{"experiment_id": exp, "model": "Fine-tuned", "split": "dev",
             **scores(dev_pred.gold_label.tolist(), dev_pred.predicted_label.tolist())},
            {"experiment_id": exp, "model": "Fine-tuned", "split": "test", **scores(test.label.tolist(), pred)}]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(STAGE3 / "classification_metrics.tsv", sep="\t", index=False, float_format="%.6f")

    # Etapa II mejor: C014 LinearSVC (dev = entrenado en train; test = entrenado en train+dev)
    s2 = pd.read_csv(STAGE2_METRICS, sep="\t")
    s2 = s2[(s2.experiment_id == "C014") | (s2.split == "test")].copy()
    s2["model"] = "Stage II best (LinearSVC C014)"
    s2["experiment_id"] = "C014"
    comp = pd.concat([s2[["model", "experiment_id", "split", *KEEP]],
                      metrics.assign(model=f"Fine-tuned {exp}")[["model", "experiment_id", "split", *KEEP]]])
    comp = comp.sort_values(["split", "model"], ascending=[True, False])
    comp.to_csv(STAGE3 / "classification_comparison.tsv", sep="\t", index=False, float_format="%.4f")

    # Errores y cambios respecto a la Etapa II en test
    s2p = pd.read_csv(STAGE2_PRED, sep="\t", dtype=str)
    s2p = s2p[s2p.split == "test"].set_index("document_id").predicted_label
    lens = [len(tok(clean(t))["input_ids"]) for t in test.review]
    detail = preds.assign(stage2_pred=preds.document_id.map(s2p), tokens=lens, truncated=[n > MAX_LENGTH for n in lens],
                          item_name=test.item_name.values, rating=test.rating.values,
                          review=test.review.map(clean).values)
    detail["ft_correct"] = detail.predicted_label == detail.gold_label
    detail["s2_correct"] = detail.stage2_pred == detail.gold_label
    detail["change"] = "ambos aciertan"
    detail.loc[detail.ft_correct & ~detail.s2_correct, "change"] = "ajuste fino corrige"
    detail.loc[~detail.ft_correct & detail.s2_correct, "change"] = "ajuste fino empeora"
    detail.loc[~detail.ft_correct & ~detail.s2_correct, "change"] = "ambos fallan"
    cols = ["document_id", "item_name", "gold_label", "predicted_label", "prob_positive", "stage2_pred", "change",
            "tokens", "truncated", "rating", "review"]
    detail[~detail.ft_correct][cols].to_csv(STAGE3 / "test_errors.tsv", sep="\t", index=False)
    detail[detail.change.isin(["ajuste fino corrige", "ajuste fino empeora"])][cols].to_csv(
        STAGE3 / "test_changes.tsv", sep="\t", index=False)

    pd.set_option("display.width", 160)
    print(f"Modelo seleccionado: {exp} ({sel['checkpoint']}, lr={sel['learning_rate']}, epochs={sel['epochs']})\n")
    print(comp[["model", "split", "accuracy", "macro_precision", "macro_recall", "macro_f1", "f1_negative",
                "f1_positive"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    m = metrics[metrics.split == "test"].iloc[0]
    print(f"\nMatriz de confusión en test (filas = real, columnas = predicho; negative, positive):\n"
          f"  [[{m.cm_tn:3d} {m.cm_fp:3d}]\n   [{m.cm_fn:3d} {m.cm_tp:3d}]]")
    print(f"\nCambios frente a la Etapa II en test:\n{detail.change.value_counts().to_string()}")
    print(f"\nErrores del ajuste fino en test: {(~detail.ft_correct).sum()} (detalle en data/stage3/test_errors.tsv)")


if __name__ == "__main__":
    main()
