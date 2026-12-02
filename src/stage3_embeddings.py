"""Etapa III, Tarea A: recuperación semántica con embeddings preentrenados.

Modelo: intfloat/multilingual-e5-small (sin ajuste fino). Se indexa el MISMO
campo que la mejor configuración de la Etapa I (content=review), con el texto
original legible: sin stemming, sin stopwords y sin lematizar. E5 exige los
prefijos "query: " y "passage: ", que se aplican siempre igual.

Reseñas más largas que 512 tokens: se dividen en fragmentos de hasta 510
tokens (sin traslape), cada fragmento se codifica con el prefijo "passage: "
y el vector del documento es el promedio de los fragmentos, renormalizado a
norma 1. Así queda exactamente un vector por documento.

Uso:
    python main.py embeddings index        # calcula y guarda un vector por documento
    python main.py embeddings benchmark    # 15 consultas, métricas y comparación con la Etapa I
    python main.py search --engine semantic --query "el juego se traba mucho"
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stage3_common import (EMB_FILE, EMB_MAX_TOKENS, EMB_META, EMB_MODEL, MODELS3, PASSAGE_PREFIX,  # noqa: E402
                           QRELS, QUERIES, QUERY_PREFIX, STAGE1_BY_QUERY, STAGE1_META, STAGE1_RANKINGS,
                           STAGE3, clean, environment, load_corpus, save_json, set_seed)

METRICS = ["P@10", "R@10", "F1@10", "RR", "nDCG@10"]
OUT_COLS = {"P@10": "P_at_10", "R@10": "R_at_10", "F1@10": "F1_at_10", "RR": "RR", "nDCG@10": "nDCG_at_10"}
LEVEL = {"1": "fácil", "2": "media", "3": "difícil"}
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(EMB_MODEL)
        _MODEL.max_seq_length = EMB_MAX_TOKENS
    return _MODEL


def chunk_text(text, tokenizer, prefix=PASSAGE_PREFIX, max_tokens=EMB_MAX_TOKENS):
    """Fragmentos legibles de a lo más max_tokens tokens contando prefijo y tokens especiales."""
    budget = max_tokens - 2 - len(tokenizer.tokenize(prefix))
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= budget:
        return [prefix + text]
    return [prefix + tokenizer.decode(ids[i:i + budget], skip_special_tokens=True).strip()
            for i in range(0, len(ids), budget)]


def build_index():
    set_seed()
    df = load_corpus()
    model = get_model()
    tok = model.tokenizer
    chunks, owner = [], []
    for i, text in enumerate(df.review.map(clean)):
        parts = chunk_text(text, tok)
        chunks.extend(parts)
        owner.extend([i] * len(parts))
    start = time.perf_counter()
    vecs = model.encode(chunks, batch_size=32, normalize_embeddings=True, show_progress_bar=True,
                        convert_to_numpy=True)
    owner = np.array(owner)
    emb = np.zeros((len(df), vecs.shape[1]), dtype=np.float32)
    for i in range(len(df)):
        v = vecs[owner == i].mean(axis=0)
        emb[i] = v / np.linalg.norm(v)
    elapsed = time.perf_counter() - start
    MODELS3.mkdir(parents=True, exist_ok=True)
    np.save(EMB_FILE, emb)
    n_chunks = np.bincount(owner, minlength=len(df))
    meta = {"model": EMB_MODEL, "document_ids": df.review_id.tolist(), "field": "review (texto original)",
            "query_prefix": QUERY_PREFIX, "passage_prefix": PASSAGE_PREFIX, "max_tokens": EMB_MAX_TOKENS,
            "aggregation": "promedio de fragmentos de <=512 tokens, renormalizado (L2)",
            "dimension": int(emb.shape[1]), "documents": len(df), "chunks": len(chunks),
            "documents_split_in_chunks": int((n_chunks > 1).sum()), "max_chunks_per_doc": int(n_chunks.max()),
            "encode_seconds": round(elapsed, 2), "environment": environment()}
    save_json(meta, EMB_META)
    STAGE3.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"document_id": df.review_id, "chunks": n_chunks}).to_csv(
        STAGE3 / "embedding_chunks.tsv", sep="\t", index=False)
    print(f"{len(df)} documentos -> {emb.shape} ({len(chunks)} fragmentos; "
          f"{meta['documents_split_in_chunks']} reseñas largas divididas) en {elapsed:.1f} s")
    print(f"Guardado: {EMB_FILE} y {EMB_META}")


def load_index():
    if not EMB_FILE.is_file():
        raise SystemExit("No hay embeddings. Ejecuta primero: python main.py embeddings index")
    meta = json.loads(EMB_META.read_text(encoding="utf-8"))
    df = load_corpus()
    if meta["document_ids"] != df.review_id.tolist():
        raise SystemExit("Los IDs del corpus no coinciden con los embeddings; vuelve a indexar.")
    if meta["model"] != EMB_MODEL:
        raise SystemExit(f"Los embeddings son de {meta['model']} y el modelo actual es {EMB_MODEL}.")
    return df, np.load(EMB_FILE), meta


def rank_query(query, df, emb):
    """Ranking completo por coseno (vectores normalizados: producto punto). Empate: ID numérico."""
    q = get_model().encode([QUERY_PREFIX + clean(query)], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = emb @ q
    ids = df.review_id.astype(int).to_numpy()
    order = np.lexsort((ids, -sims))
    return [(str(df.review_id.iloc[i]), float(sims[i])) for i in order]


def search(query, top=10):
    df, emb, _ = load_index()
    ranking = rank_query(query, df, emb)
    raw = df.set_index("review_id")
    return [{"rank": i, "document_id": d, "score": s, "item_name": raw.loc[d, "item_name"],
             "rating": raw.loc[d, "rating"], "review": raw.loc[d, "review"]}
            for i, (d, s) in enumerate(ranking[:top], 1)]


def summary(table):
    rows = []
    for level, block in [("1", table[table.difficulty_level == "1"]), ("2", table[table.difficulty_level == "2"]),
                         ("3", table[table.difficulty_level == "3"]), ("overall", table)]:
        rows.append({"difficulty_level": level, "queries": block.query_id.nunique(),
                     **{OUT_COLS[m]: block[OUT_COLS[m]].mean() for m in METRICS}})
    return pd.DataFrame(rows)


def run_benchmark():
    from benchmark import load_benchmark, metrics_for_query   # mismas definiciones de la Etapa I
    q, r = load_benchmark(require_lock=True)
    df, emb, meta = load_index()
    judgments = {qid: dict(zip(b.document_id, b.relevance)) for qid, b in r.groupby("query_id")}
    rank_rows, metric_rows, top_docs = [], [], {}
    for row in q.itertuples(index=False):
        ranking = rank_query(row.query, df, emb)
        assert len({d for d, _ in ranking[:10]}) == 10
        top_docs[row.query_id] = [d for d, _ in ranking[:10]]
        for pos, (doc, score) in enumerate(ranking[:10], 1):
            rank_rows.append({"query_id": row.query_id, "document_id": doc, "rank": pos, "score": round(score, 8)})
        m = metrics_for_query(ranking, judgments[row.query_id])
        metric_rows.append({"query_id": row.query_id, "difficulty_level": row.difficulty_level,
                            "model": "Embeddings", **{OUT_COLS[k]: m[k] for k in METRICS},
                            "relevant_in_top10": m["relevant_in_top10"], "relevant_total": m["relevant_total"]})
    STAGE3.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rank_rows).to_csv(STAGE3 / "embeddings_rankings.tsv", sep="\t", index=False)

    s1 = pd.read_csv(STAGE1_BY_QUERY, sep="\t", dtype={"query_id": str, "difficulty_level": str})
    s1 = s1.rename(columns=OUT_COLS).assign(model="Stage I best")
    emb_t = pd.DataFrame(metric_rows)
    cols = ["query_id", "difficulty_level", "model", *OUT_COLS.values(), "relevant_in_top10", "relevant_total"]
    comp = pd.concat([s1[cols], emb_t[cols]]).sort_values(["query_id", "model"], ascending=[True, False])
    comp.to_csv(STAGE3 / "retrieval_comparison.tsv", sep="\t", index=False, float_format="%.6f")

    avg = pd.concat([summary(s1).assign(model="Stage I best"), summary(emb_t).assign(model="Embeddings")])
    diff = summary(emb_t).set_index("difficulty_level")[list(OUT_COLS.values())] - \
        summary(s1).set_index("difficulty_level")[list(OUT_COLS.values())]
    diff = diff.reset_index().assign(model="Diferencia (Emb - Stage I)", queries=5)
    diff.loc[diff.difficulty_level == "overall", "queries"] = 15
    avg = pd.concat([avg, diff])[["difficulty_level", "model", "queries", *OUT_COLS.values()]]
    avg.to_csv(STAGE3 / "retrieval_averages.tsv", sep="\t", index=False, float_format="%.6f")

    # Diferencias por consulta, para el análisis de casos (A2)
    s1_top = pd.read_csv(STAGE1_RANKINGS, sep="\t", dtype=str).groupby("query_id").document_id.apply(list)
    rels = {qid: {d for d, v in j.items() if int(v) > 0} for qid, j in judgments.items()}
    a = s1.set_index("query_id")
    b = emb_t.set_index("query_id")
    cases = []
    for row in q.itertuples(index=False):
        qid = row.query_id
        only_emb = [d for d in top_docs[qid] if d not in s1_top[qid]]
        only_s1 = [d for d in s1_top[qid] if d not in top_docs[qid]]
        cases.append({"query_id": qid, "difficulty_level": row.difficulty_level, "query": row.query,
                      **{f"d_{OUT_COLS[m]}": b.loc[qid, OUT_COLS[m]] - a.loc[qid, OUT_COLS[m]] for m in METRICS},
                      "hits_stage1": int(a.loc[qid, "relevant_in_top10"]),
                      "hits_embeddings": int(b.loc[qid, "relevant_in_top10"]),
                      "shared_top10": 10 - len(only_emb),
                      "relevant_only_embeddings": " ".join(d for d in only_emb if d in rels[qid]),
                      "relevant_only_stage1": " ".join(d for d in only_s1 if d in rels[qid]),
                      "nonrelevant_only_embeddings": " ".join(d for d in only_emb if d not in rels[qid])})
    cases = pd.DataFrame(cases)
    cases["outcome"] = np.select([cases.d_nDCG_at_10 > 1e-9, cases.d_nDCG_at_10 < -1e-9],
                                 ["mejora", "empeora"], "igual")
    cases.to_csv(STAGE3 / "retrieval_cases.tsv", sep="\t", index=False, float_format="%.6f")
    stage1 = json.loads(STAGE1_META.read_text(encoding="utf-8"))
    save_json({"embedding_model": meta["model"], "stage1_best": {k: stage1[k] for k in ["content", "features", "weight"]},
               "queries": len(q), "environment": environment()}, STAGE3 / "retrieval_run.json")

    pd.set_option("display.width", 160)
    print("PROMEDIOS (Etapa I mejor = review | unigram | tfidf)\n")
    print(avg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nPOR CONSULTA (diferencia Embeddings - Etapa I)\n")
    print(cases[["query_id", "difficulty_level", "d_P_at_10", "d_RR", "d_nDCG_at_10", "hits_stage1",
                 "hits_embeddings", "outcome"]].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    print(f"\nArchivos en {STAGE3}: embeddings_rankings.tsv, retrieval_comparison.tsv, "
          "retrieval_averages.tsv, retrieval_cases.tsv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["index", "benchmark"])
    args = ap.parse_args()
    build_index() if args.action == "index" else run_benchmark()


if __name__ == "__main__":
    main()
