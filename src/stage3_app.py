"""Etapa III: clasificación con el modelo ajustado y resumen de resultados.

Uso:
    python main.py classify --text "Se traba cada cinco minutos, no lo recomiendo"
    python main.py classify --id 57              # reseña del corpus (muestra real, Etapa II y ajuste fino)
    python main.py stage3                         # comparación de recuperación y métricas de clasificación

Búsqueda (cambia entre la mejor configuración léxica de la Etapa I y la semántica):
    python main.py search --engine lexical  --query "mala optimización"
    python main.py search --engine semantic --query "mala optimización"
    python main.py search --engine semantic --qid Q11
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stage3_common import FT_DIR, LABELS, STAGE2_PRED, STAGE3, clean, load_splits  # noqa: E402

SENT_ES = {"positive": "POSITIVO", "negative": "NEGATIVO"}
_FT = None


def load_classifier():
    global _FT
    if _FT is None:
        if not (FT_DIR / "config.json").exists():
            sys.exit(f"No existe el modelo ajustado en {FT_DIR}. Descárgalo (ver README) "
                     "o entrénalo con: python main.py finetune")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _FT = (AutoTokenizer.from_pretrained(FT_DIR),
               AutoModelForSequenceClassification.from_pretrained(FT_DIR).to(device),
               json.loads((FT_DIR / "selection.json").read_text(encoding="utf-8")))
    return _FT


def classify(texts):
    from stage3_finetune import predict
    tok, model, _ = load_classifier()
    proba = predict(model, tok, list(texts))
    return [(LABELS[p.argmax()], float(p[1])) for p in proba]


def cmd_classify(args):
    tok, model, sel = load_classifier()
    print(f"Modelo: {sel['checkpoint']} ajustado ({sel['experiment_id']}, lr={sel['learning_rate']}, "
          f"epochs={sel['epochs']}, max_length={sel['max_length']})")
    if args.text:
        label, p = classify([args.text])[0]
        print(f"Texto: {clean(args.text)[:400]}")
        print(f"Sentimiento predicho: {SENT_ES[label]}  (P(positive) = {p:.3f})")
        return
    docs = pd.concat(load_splits().values()).set_index("document_id")
    if args.id not in docs.index:
        sys.exit(f"No existe document_id={args.id}")
    row = docs.loc[args.id]
    label, p = classify([row.review])[0]
    s2 = pd.read_csv(STAGE2_PRED, sep="\t", dtype=str)
    s2 = s2[(s2.document_id == args.id) & (s2.split.isin(["test", "dev"]))]
    print(f"doc={args.id} | {row.item_name} | partición={row.split} | real={SENT_ES[row.label]}")
    print(f"  Ajuste fino: {SENT_ES[label]} (P(positive) = {p:.3f})")
    if row.split == "test" and len(s2):
        print(f"  Etapa II (LinearSVC): {SENT_ES[s2.iloc[0].predicted_label]}")
    if row.split == "train":
        print("  (reseña de train: el modelo la vio durante el entrenamiento)")
    print(f"  {clean(row.review)[:500]}")


def cmd_summary(_args):
    pd.set_option("display.width", 160)
    f = lambda x: f"{x:.4f}"  # noqa: E731
    path = STAGE3 / "retrieval_averages.tsv"
    if path.exists():
        print("TAREA A. RECUPERACIÓN TOP-10: Etapa I mejor (review | unigram | tfidf) vs. embeddings\n")
        print(pd.read_csv(path, sep="\t", dtype={"difficulty_level": str}).to_string(index=False, float_format=f))
    else:
        print("Falta: python main.py embeddings benchmark")
    for name, title in [("fine_tuning_experiments.tsv", "TAREA B. EXPERIMENTOS DE AJUSTE FINO (dev)"),
                        ("classification_comparison.tsv", "TAREA B. ETAPA II MEJOR vs. AJUSTE FINO")]:
        path = STAGE3 / name
        print(f"\n{title}\n")
        print(pd.read_csv(path, sep="\t").to_string(index=False, float_format=f) if path.exists()
              else f"Falta {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("classify")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--id")
    p.set_defaults(fn=cmd_classify)
    sub.add_parser("summary").set_defaults(fn=cmd_summary)
    args = ap.parse_args()
    if not args.cmd:
        ap.print_help()
        sys.exit(1)
    args.fn(args)


if __name__ == "__main__":
    main()
