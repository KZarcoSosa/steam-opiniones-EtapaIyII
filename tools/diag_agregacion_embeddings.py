"""Etapa III, diagnóstico POSTERIOR (no cambia el sistema reportado).

Recalcula las métricas de la recuperación semántica con tres formas de combinar
los fragmentos de las reseñas de más de 512 tokens:
    mean  = promedio de fragmentos (configuración reportada)
    max   = fragmento con mayor coseno contra la consulta
    first = solo el primer fragmento (equivale a truncar a 512 tokens)
Usa las mismas 15 consultas de evaluación, por eso NO se usa para elegir la
configuración. Correr desde la raíz del repo:
    python tools/diag_agregacion_embeddings.py
Salida: data/stage3/diag_aggregation.tsv
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'src')
import stage3_embeddings as s3
from benchmark import load_benchmark, metrics_for_query
from stage3_common import load_corpus, clean
q, r = load_benchmark(require_lock=True)
df = load_corpus(); m = s3.get_model(); tok = m.tokenizer
chunks, owner = [], []
for i, t in enumerate(df.review.map(clean)):
    p = s3.chunk_text(t, tok); chunks += p; owner += [i]*len(p)
V = m.encode(chunks, batch_size=32, normalize_embeddings=True, convert_to_numpy=True); owner = np.array(owner)
first = np.stack([V[owner==i][0] for i in range(len(df))])
J = {qid: dict(zip(b.document_id, b.relevance)) for qid, b in r.groupby('query_id')}
ids = df.review_id.astype(int).to_numpy()
rows = []
for name in ['mean', 'max', 'first']:
    for row in q.itertuples(index=False):
        qv = m.encode([s3.QUERY_PREFIX + clean(row.query)], normalize_embeddings=True, convert_to_numpy=True)[0]
        cs = V @ qv
        if name == 'first': sims = first @ qv
        else: sims = np.array([cs[owner==i].mean() if name=='mean' else cs[owner==i].max() for i in range(len(df))])
        if name == 'mean':
            E = np.load('models/stage3/embeddings.npy'); sims = E @ qv
        order = np.lexsort((ids, -sims)); rk = [(str(df.review_id.iloc[i]), float(sims[i])) for i in order]
        mm = metrics_for_query(rk, J[row.query_id]); top = [d for d, _ in rk[:10]]
        L = df.set_index('review_id').review.str.split().str.len()
        rows.append({'variant': name, 'query_id': row.query_id, 'level': row.difficulty_level, **{k: mm[k] for k in ['P@10','R@10','F1@10','RR','nDCG@10']}, 'median_words_top10': float(L.loc[top].median())})
d = pd.DataFrame(rows); d.to_csv('data/stage3/diag_aggregation.tsv', sep='\t', index=False)
print(d.groupby('variant')[['P@10','R@10','F1@10','RR','nDCG@10','median_words_top10']].mean().round(4).to_string())
print(d.groupby(['variant','level'])[['P@10','nDCG@10']].mean().round(4).to_string())
