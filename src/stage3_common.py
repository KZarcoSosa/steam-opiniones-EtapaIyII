"""Etapa III: rutas, modelos y utilidades compartidas.

Los modelos se descargan de Hugging Face la primera vez (no se necesita token).
Las rutas de los modelos se pueden cambiar con variables de entorno, por ejemplo
para usar una copia local:  STAGE3_EMB_MODEL=/ruta/al/modelo
"""
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STAGE3 = DATA / "stage3"
MODELS3 = ROOT / "models" / "stage3"

RAW = DATA / "opinions_raw_corpus.tsv"
QUERIES = DATA / "benchmark" / "queries.tsv"
QRELS = DATA / "benchmark" / "qrels.tsv"
LABELED = DATA / "stage2" / "labeled_documents.tsv"           # particiones de la Etapa II
STAGE1_BY_QUERY = DATA / "results" / "metrics_by_query.tsv"   # mejor configuración de la Etapa I
STAGE1_RANKINGS = DATA / "rankings.tsv"
STAGE1_META = DATA / "results" / "run_metadata.json"
STAGE2_PRED = DATA / "stage2" / "classification_predictions.tsv"
STAGE2_METRICS = DATA / "stage2" / "classification_metrics.tsv"

# --- Tarea A: un solo modelo de embeddings, sin ajuste fino ---
EMB_MODEL = os.environ.get("STAGE3_EMB_MODEL", "intfloat/multilingual-e5-small")
QUERY_PREFIX = "query: "      # prefijos que prescribe el modelo E5
PASSAGE_PREFIX = "passage: "
EMB_MAX_TOKENS = 512          # límite de posiciones del modelo
EMB_FILE = MODELS3 / "embeddings.npy"
EMB_META = MODELS3 / "embeddings_meta.json"

# --- Tarea B: un solo codificador Transformer con cabeza de clasificación ---
FT_CHECKPOINT = os.environ.get("STAGE3_FT_MODEL", "distilbert/distilbert-base-multilingual-cased")
FT_DIR = MODELS3 / "finetuned"            # checkpoint seleccionado (no se sube a GitHub, pesa ~520 MB)
FT_RUNS = MODELS3 / "runs"                # checkpoints temporales de cada experimento
LABELS = ["negative", "positive"]         # mismas clases y mapeo que la Etapa II
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
SEED = 42
FINAL_LOCK = STAGE3 / "final_test_done.json"


def set_seed(seed=SEED):
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    try:
        from transformers import set_seed as hf_set_seed
        hf_set_seed(seed)
    except ImportError:
        pass


def environment():
    """Versiones, hardware y fecha para la evidencia reproducible."""
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for mod in ["numpy", "pandas", "sklearn", "torch", "transformers", "sentence_transformers",
                "accelerate", "datasets"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.cuda.is_available()
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    info["cpu_count"] = os.cpu_count()
    return info


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_corpus():
    """Corpus crudo con los mismos IDs que la Etapa I (review_id = document_id)."""
    import pandas as pd
    df = pd.read_csv(RAW, sep="\t", dtype=str, keep_default_na=False)
    df = df[df.review.str.strip() != ""].reset_index(drop=True)
    return df


def load_splits():
    """Particiones train/dev/test y etiquetas EXACTAS de la Etapa II."""
    import pandas as pd
    df = pd.read_csv(LABELED, sep="\t", dtype=str, keep_default_na=False)
    assert set(df.label) == set(LABELS), set(df.label)
    assert set(df.split) == {"train", "dev", "test"}, set(df.split)
    assert df.document_id.is_unique
    # X = texto original de la reseña; rating y label nunca entran al modelo.
    return {s: df[df.split == s].reset_index(drop=True) for s in ["train", "dev", "test"]}


def clean(text):
    return " ".join(str(text).split())
