"""Etapa III, Tarea A: variantes de la recuperación semántica (sugerencia del profesor).

La versión 1 (A1) es la reportada en la sección 3 y NO se modifica: e5-small,
fragmentos sin traslape y promedio. Aquí se prueban, con el MISMO benchmark
congelado (15 consultas y qrels de la Etapa I) y las MISMAS métricas:

    A1  multilingual-e5-small, fragmentos de 510 tokens sin traslape, promedio  (versión 1, recalculada)
    A2  multilingual-e5-small, ventanas con TRASLAPE (avanzan media ventana), puntaje = mejor ventana
    A3  multilingual-e5-base (modelo más potente), traslape + mejor ventana
    A4  BAAI/bge-m3 (modelo más potente, hasta 8,192 tokens), traslape + mejor ventana

Como las 15 consultas son las de evaluación, se reportan TODAS las variantes;
ninguna reemplaza a la versión 1 como resultado oficial.

Genera en data/stage3/:
    embeddings_variants_metrics.tsv    métricas por consulta y variante
    embeddings_variants_averages.tsv   promedios por dificultad y globales (incluye la Etapa I)
    embeddings_variants_rankings.tsv   Top-10 de cada variante
    embeddings_variants_run.json       modelos, ventanas, tiempos, documentos sin juicio, sesgo a reseñas largas, entorno

Uso:
    python main.py embeddings-variants
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stage3_common import STAGE1_BY_QUERY, STAGE3, clean, environment, load_corpus, save_json, set_seed  # noqa: E402

TEST_MODEL = os.environ.get("STAGE3_TEST_MODEL")  # solo para pruebas locales sin internet
VARIANTS = {
    "A1": {"model": "intfloat/multilingual-e5-small", "max_tokens": 512, "query_prefix": "query: ",
           "passage_prefix": "passage: ", "overlap": False, "aggregation": "mean",
           "description": "e5-small, sin traslape, promedio de fragmentos (versión 1)"},
    "A2": {"model": "intfloat/multilingual-e5-small", "max_tokens": 512, "query_prefix": "query: ",
           "passage_prefix": "passage: ", "overlap": True, "aggregation": "max",
           "description": "e5-small, ventanas con traslape del 50 %, mejor ventana"},
    "A3": {"model": "intfloat/multilingual-e5-base", "max_tokens": 512, "query_prefix": "query: ",
           "passage_prefix": "passage: ", "overlap": True, "aggregation": "max",
           "description": "e5-base (768 dim.), ventanas con traslape del 50 %, mejor ventana"},
    "A4": {"model": "BAAI/bge-m3", "max_tokens": 8192, "query_prefix": "", "passage_prefix": "",
           "overlap": True, "aggregation": "max",
           "description": "bge-m3 (1024 dim., hasta 8,192 tokens), traslape + mejor ventana si hiciera falta"},
}
METRICS = {"P@10": "P_at_10", "R@10": "R_at_10", "F1@10": "F1_at_10", "RR": "RR", "nDCG@10": "nDCG_at_10"}


def windows(text, tok, prefix, max_tokens, overlap):
    """Ventanas legibles de a lo más max_tokens tokens (con prefijo y tokens especiales).
    Con traslape, cada ventana empieza a la mitad de la anterior."""
    budget = max_tokens - 2 - len(tok.tokenize(prefix)) if prefix else max_tokens - 2
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= budget:
        return [prefix + text]
    step = budget // 2 if overlap else budget
    starts = list(range(0, len(ids) - budget + step, step)) if overlap else list(range(0, len(ids), budget))
    out = []
    for s in starts:
        out.append(prefix + tok.decode(ids[s:s + budget], skip_special_tokens=True).strip())
        if s + budget >= len(ids):
            break
    return out


def run_variant(vid, cfg, df, queries, judgments):
    from sentence_transformers import SentenceTransformer
    import torch
    name = TEST_MODEL or cfg["model"]
    model = SentenceTransformer(name, device="cuda" if torch.cuda.is_available() else "cpu")
    model.max_seq_length = min(cfg["max_tokens"], getattr(model.tokenizer, "model_max_length", cfg["max_tokens"]))
    max_tokens = model.max_seq_length
    tok = model.tokenizer
    texts, owner = [], []
    for i, t in enumerate(df.review.map(clean)):
        parts = windows(t, tok, cfg["passage_prefix"], max_tokens, cfg["overlap"])
        texts += parts
        owner += [i] * len(parts)
    owner = np.array(owner)
    start = time.perf_counter()
    batch = 4 if max_tokens > 512 else 32
    # de menor a mayor longitud para no desperdiciar relleno con textos largos
    order = np.argsort([len(t) for t in texts])
    enc = model.encode([texts[k] for k in order], batch_size=batch, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=False)
    vecs = np.zeros_like(enc)
    vecs[order] = enc
    q_vecs = model.encode([cfg["query_prefix"] + clean(q) for q in queries["query"]], normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False)
    seconds = time.perf_counter() - start
    if cfg["aggregation"] == "mean":  # un vector por documento, como en la versión 1
        doc = np.stack([vecs[owner == i].mean(axis=0) for i in range(len(df))])
        doc /= np.linalg.norm(doc, axis=1, keepdims=True)

    from benchmark import metrics_for_query
    ids = df.review_id.astype(int).to_numpy()
    words = df.review.str.split().str.len().to_numpy()
    rows, ranks = [], []
    for qi, q in enumerate(queries.itertuples(index=False)):
        if cfg["aggregation"] == "mean":
            sims = doc @ q_vecs[qi]
        else:
            s = vecs @ q_vecs[qi]
            sims = np.full(len(df), -np.inf)
            np.maximum.at(sims, owner, s)
        order_q = np.lexsort((ids, -sims))
        ranking = [(str(df.review_id.iloc[k]), float(sims[k])) for k in order_q]
        m = metrics_for_query(ranking, judgments[q.query_id])
        top = order_q[:10]
        rows.append({"variant": vid, "query_id": q.query_id, "difficulty_level": q.difficulty_level,
                     **{v: m[k] for k, v in METRICS.items()}, "relevant_in_top10": m["relevant_in_top10"],
                     "unjudged_in_top10": sum(str(df.review_id.iloc[k]) not in judgments[q.query_id] for k in top),
                     "median_words_top10": float(np.median(words[top]))})
        ranks += [{"variant": vid, "query_id": q.query_id, "rank": r + 1, "document_id": str(df.review_id.iloc[k]),
                   "score": round(float(sims[k]), 6)} for r, k in enumerate(top)]
    n_win = np.bincount(owner, minlength=len(df))
    info = {"model": name, "dimension": int(vecs.shape[1]), "max_tokens": int(max_tokens),
            "windows": len(texts), "documents_split": int((n_win > 1).sum()), "encode_seconds": round(seconds, 1),
            **{k: cfg[k] for k in ["overlap", "aggregation", "query_prefix", "passage_prefix", "description"]}}
    del model
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    return rows, ranks, info


def averages(table, label):
    out = []
    for lvl in ["1", "2", "3", "overall"]:
        b = table if lvl == "overall" else table[table.difficulty_level == lvl]
        out.append({"variant": label, "difficulty_level": lvl, "queries": len(b),
                    **{v: b[v].mean() for v in METRICS.values()}})
    return out


def main():
    from benchmark import load_benchmark
    set_seed()
    q, r = load_benchmark(require_lock=True)
    df = load_corpus()
    judgments = {qid: dict(zip(b.document_id, b.relevance)) for qid, b in r.groupby("query_id")}
    all_rows, all_ranks, info = [], [], {}
    for vid, cfg in VARIANTS.items():
        print(f"== {vid}: {cfg['description']}", flush=True)
        rows, ranks, info[vid] = run_variant(vid, cfg, df, q, judgments)
        all_rows += rows
        all_ranks += ranks
        t = pd.DataFrame(rows)
        print(f"   nDCG@10 = {t.nDCG_at_10.mean():.4f}  P@10 = {t.P_at_10.mean():.4f}  MRR = {t.RR.mean():.4f}"
              f"  ({info[vid]['windows']} ventanas, {info[vid]['encode_seconds']} s)", flush=True)
    met = pd.DataFrame(all_rows)
    STAGE3.mkdir(parents=True, exist_ok=True)
    met.to_csv(STAGE3 / "embeddings_variants_metrics.tsv", sep="\t", index=False, float_format="%.6f")
    pd.DataFrame(all_ranks).to_csv(STAGE3 / "embeddings_variants_rankings.tsv", sep="\t", index=False)

    s1 = pd.read_csv(STAGE1_BY_QUERY, sep="\t", dtype={"query_id": str, "difficulty_level": str}).rename(columns=METRICS)
    avg = averages(s1, "Etapa I")
    for vid in VARIANTS:
        avg += averages(met[met.variant == vid], vid)
    avg = pd.DataFrame(avg)
    avg.to_csv(STAGE3 / "embeddings_variants_averages.tsv", sep="\t", index=False, float_format="%.6f")

    for vid in VARIANTS:
        t = met[met.variant == vid]
        rk = pd.DataFrame(all_ranks)
        rk = rk[rk.variant == vid]
        vc = rk.document_id.value_counts()
        info[vid].update({"unjudged_in_top10": int(t.unjudged_in_top10.sum()), "distinct_docs_top10": int(vc.size),
                          "most_frequent_doc": vc.index[0], "most_frequent_doc_queries": int(vc.iloc[0]),
                          "median_words_top10": float(np.median(t.median_words_top10)),
                          "queries_better_than_stage1": int((t.set_index("query_id").nDCG_at_10 >
                                                             s1.set_index("query_id").nDCG_at_10 + 1e-9).sum())})
    save_json({"variants": info, "benchmark": "15 consultas y qrels congelados de la Etapa I",
               "note": "La versión 1 (A1) es la oficial; las demás son experimentos adicionales evaluados con las "
                       "mismas consultas, por lo que se reportan todas.", "environment": environment()},
              STAGE3 / "embeddings_variants_run.json")

    pd.set_option("display.width", 160)
    ov = avg[avg.difficulty_level == "overall"].drop(columns="difficulty_level")
    print("\nPROMEDIOS GLOBALES (15 consultas)\n")
    print(ov.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nnDCG@10 POR NIVEL\n")
    print(avg.pivot(index="variant", columns="difficulty_level", values="nDCG_at_10")
          .reindex(["Etapa I", *VARIANTS]).to_string(float_format=lambda x: f"{x:.4f}"))
    print("\nSESGO Y JUICIOS\n")
    for vid, d in info.items():
        print(f"{vid}: sin juicio {d['unjudged_in_top10']}/150 · documentos distintos {d['distinct_docs_top10']} · "
              f"más repetido {d['most_frequent_doc']} en {d['most_frequent_doc_queries']} consultas · "
              f"mediana de palabras {d['median_words_top10']:.0f} · consultas que superan a la Etapa I "
              f"{d['queries_better_than_stage1']}")


if __name__ == "__main__":
    main()
