# Recuperación de opiniones de Steam — PLN, Práctica II (Etapas I, II y III)

Buscador de opiniones con el **Modelo de Espacio Vectorial (VSM)** y **similitud coseno** sobre **492 reseñas de Steam en español** de **12 videojuegos**. El usuario escribe un aspecto o experiencia en texto libre y el sistema devuelve el **Top-10** de reseñas más parecidas.

**Equipo:** Lecanda Castillo Ángel · Ruiz Martinez Erick · Zarco Sosa Kevin

## Índice

| Etapa | Documentación en este README | Reporte |
|---|---|---|
| **I.** Búsqueda con VSM y similitud coseno | [Ir a la Etapa I](#etapa-1) | [`docs/reporte.pdf`](docs/reporte.pdf) |
| **II.** Análisis de sentimiento supervisado | [Ir a la Etapa II](#etapa-2) | [`docs/reporte_etapa2.pdf`](docs/reporte_etapa2.pdf) |
| **III.** Embeddings y ajuste fino de un Transformer | [Ir a la Etapa III](#etapa-3) | [`docs/reporte_etapa3.pdf`](docs/reporte_etapa3.pdf) |

---

<a id="etapa-1"></a>

# Etapa I — Búsqueda con VSM y similitud coseno

## Dónde está cada entregable (sección 11 — Evidencias)

| Entregables | Archivo / carpeta | Notas |
|---|---|---|
| **Código fuente** | [`main.py`](main.py), [`src/`](src) | Un script por etapa (ver tabla de comandos) |
| **Corpus crudo** (sec. 5) | [`data/opinions_raw_corpus.tsv`](data/opinions_raw_corpus.tsv) | 492 reseñas con todos los campos de la sec. 5 (`review_id`, `item_id`, `item_name`, `review`, `rating`, `date`, `category`, `source`, `url`, …) |
| Respuestas originales de la API | [`data/raw/kevin/`](data/raw/kevin), [`data/raw/angel/`](data/raw/angel), [`data/raw/erick/`](data/raw/erick) | JSONL exactamente como los devolvió Steam, un archivo por juego |
| Estadísticas del corpus | [`data/corpus_stats.txt`](data/corpus_stats.txt) | Distribución por juego, rating, idioma, año, género e integrante |
| Reseñas excluidas | [`data/excluded_reviews.tsv`](data/excluded_reviews.tsv) | 21 reseñas en otro idioma o con arte ASCII, con el motivo |
| **Corpus normalizado** (sec. 6) | [`data/opinions_normalized_corpus.tsv`](data/opinions_normalized_corpus.tsv) | Columnas `review_norm` (solo reseña) e `item_review_norm` (nombre del juego + reseña) |
| **Representaciones vectoriales** (sec. 7) | [`models/v1/`](models/v1) | 12 configuraciones: matriz dispersa `.npz` + vectorizador `.joblib` (equivalente a los PKL) + `manifest.json` |
| **Benchmark: consultas** (sec. 9) | [`data/benchmark/queries.tsv`](data/benchmark/queries.tsv) | 15 consultas: 5 fáciles, 5 medias, 5 difíciles |
| **Benchmark: documentos relevantes** (sec. 9) | [`data/benchmark/qrels.tsv`](data/benchmark/qrels.tsv) | 180 juicios (12 por consulta; relevancia 1 = parcial, 2 = muy relevante) |
| Congelamiento del benchmark | [`data/benchmark/benchmark_lock.json`](data/benchmark/benchmark_lock.json) | Sumas SHA-256 de corpus, consultas y qrels |
| **Rankings del sistema** (sec. 9) | [`data/rankings.tsv`](data/rankings.tsv) | Top-10 por consulta (`query_id`, `document_id`, `rank`, `score`) con review + unigramas + TF-IDF |
| **Resultados por consulta y promedios** | [`data/results/metrics_by_query.tsv`](data/results/metrics_by_query.tsv), [`data/results/metrics_summary.tsv`](data/results/metrics_summary.tsv) | P@10, R@10, F1@10, RR/MRR, nDCG@10, por consulta y por nivel |
| **Salida del evaluador del profesor** | [`data/results/evaluacion_profesor/`](data/results/evaluacion_profesor) | `salida_evaluador.txt` (lo que imprime) y `evaluation_results.tsv`. El script original, sin modificar, está en [`tools/evaluador_profesor/`](tools/evaluador_profesor) |
| Comparación de las 12 configuraciones | [`data/results/all_configurations.tsv`](data/results/all_configurations.tsv) | Métricas promedio de cada combinación |
| **Análisis de errores** (sec. 12) | Sección 9 del reporte y [`docs/analisis_errores.tsv`](docs/analisis_errores.tsv) | 5 consultas con mejor y 5 con peor desempeño, con la causa de cada una (evidencia automática en [`data/results/error_analysis_draft.tsv`](data/results/error_analysis_draft.tsv)) |
| **Documento PDF** (resultados, análisis de errores, integrantes) | **[`docs/reporte.pdf`](docs/reporte.pdf)**  | Portada, corpus, normalización, representaciones, benchmark, resultados, evaluador oficial, comparación de las 12 configuraciones y análisis de errores |
| Explicación detallada del proceso | [`docs/GUIA.md`](docs/GUIA.md) | Recolección y normalización paso a paso |

---

## Resultados (evaluador del profesor)

Configuración: `review` + `unigram` + `tfidf`. Salida completa en [`data/results/evaluacion_profesor/salida_evaluador.txt`](data/results/evaluacion_profesor/salida_evaluador.txt).

| P@10 | R@10 | F1@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| 0.2733 | 0.2278 | 0.2485 | 0.5873 | 0.2740 |

| Nivel | P@10 | R@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| 1 Fácil | 0.440 | 0.367 | 0.695 | 0.410 |
| 2 Media | 0.240 | 0.200 | 0.567 | 0.259 |
| 3 Difícil | 0.140 | 0.117 | 0.500 | 0.153 |

- **Mejores consultas (nDCG@10):** Q01, Q03, Q09, Q02 y Q08.
- **Peores consultas (nDCG@10):** Q11, Q13, Q06, Q07 y Q12.

`python main.py casos` imprime esta lista con el texto y las métricas de cada consulta.

---

## Cómo se cumple cada sección del documento

| Sección | Qué se hizo | Dónde |
|---|---|---|
| **4. Recolección** | API pública de Steam (`store.steampowered.com/appreviews/<appid>?json=1`), sin login ni API key. Idiomas `latam` y `spanish`. Se piden negativas y positivas por separado para equilibrar el rating. Mínimo 15 palabras por reseña. Pausa de 1.5 s entre peticiones, reintentos ante errores/429 y log de errores. No se guarda el identificador del autor. | `src/collect_steam.py`, `config/apps.json` |
| **5. Corpus crudo** | Unión de los tres integrantes, sin duplicados, filtro de idioma, 41 reseñas por juego, `review_id` consecutivo | `src/merge_corpus.py` |
| **6. Normalización** | spaCy `es_core_news_sm`: limpieza (BBCode, URLs, caracteres de control), tokenización, POS, eliminación de artículos, preposiciones, conjunciones y pronombres, lematización, minúsculas y sin acentos. Se conservan "no", "muy" y "nunca". | `src/normalize.py` |
| **7. Representación** | 2 contenidos (`review`, `item_review`) × 2 características (unigramas, bigramas) × 3 pesos (frecuencia, binaria, TF-IDF) = 12 modelos | `src/vectorize.py` |
| **8. Consulta** | La consulta se normaliza con **la misma función** que el corpus, se vectoriza y se compara por coseno. Se muestra el Top-10. | `src/retrieve.py` |
| **9. Benchmark** | 15 consultas en 3 niveles con sus juicios; rankings y métricas | `src/benchmark.py`, `data/benchmark/` |
| **10. Interfaz** | Comandos separados en `main.py` | ver abajo |
| **11. Evidencias** | Tabla de arriba | |
| **12. Análisis de errores** | 5 mejores y 5 peores consultas con sus causas | `docs/reporte.pdf` (sección 9), `docs/analisis_errores.tsv` |
| **13. Criterio de término** | Se puede actualizar el corpus, generar representaciones, consultar en texto libre, ver el Top-10 y medir el benchmark. El `rating` se conserva para etapas posteriores. | |

---

## Instalación

Python 3.10 o posterior. En Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download es_core_news_sm
```

En Linux/macOS se activa con `source .venv/bin/activate`. El modelo `es_core_news_sm` es obligatorio para normalizar las consultas igual que el corpus.

## Comandos (sección 10 — Interfaz)

| Tarea | Comando |
|---|---|
| Recolectar / actualizar el corpus ⚠ | `python main.py collect --member kevin` |
| Unir el corpus ⚠ | `python main.py merge --max-per-game 41` |
| Normalizar | `python main.py normalize` |
| Ver la normalización paso a paso | `python main.py demo --text "mala optimización y bajos FPS"` |
| Generar las 12 representaciones | `python main.py vectorize` |
| **Consultar (Top-10)** | `python main.py search --query "el juego se traba y baja de FPS" --content review --features unigram --weight tfidf` |
| Correr las 5 consultas de un nivel del benchmark | `python main.py search --nivel 1` (también `--qid Q02`) |
| Validar el benchmark | `python main.py benchmark --validate` |
| **Correr el benchmark y las métricas** | `python main.py benchmark` (`--all` compara las 12 configuraciones) |
| Evaluador del profesor | `python tools/evaluador_profesor/evaluate_ir_metrics.py data/rankings.tsv data/benchmark/qrels.tsv --output data/results/evaluacion_profesor/evaluation_results.tsv` |
| Mejores y peores consultas | `python main.py casos` (también `--nivel 2` o `--por-nivel`) |
| Pruebas automáticas | `python -m pytest -q tests/test_retrieval.py` |

Opciones de búsqueda: `--content review|item_review`, `--features unigram|bigram`, `--weight frequency|binary|tfidf`.

⚠ `collect` y `merge` cambian los `review_id`, y los juicios de `qrels.tsv` dejarían de coincidir. No hay que correrlos para revisar la entrega.

## Estructura

```text
main.py                              Interfaz de comandos
config/apps.json                     Juegos que bajó cada integrante
src/collect_steam.py                 Recolección (API pública de Steam)
src/merge_corpus.py                  Unión, filtro y estadísticas
src/normalize.py                     Normalización con spaCy
src/demo_normalize.py                Demostración paso a paso de la normalización
src/vectorize.py                     12 modelos VSM
src/retrieve.py                      Consulta, coseno y Top-10
src/benchmark.py                     Validación, rankings y métricas
src/error_analysis.py                Insumos para el análisis de errores
src/best_worst.py                    Mejores y peores consultas
data/raw/<integrante>/               JSONL originales de Steam
data/opinions_raw_corpus.tsv         Corpus crudo
data/opinions_normalized_corpus.tsv  Corpus normalizado
data/benchmark/                      queries.tsv, qrels.tsv, auditoría y lock
data/rankings.tsv                    Top-10 por consulta
data/results/                        Métricas y salida del evaluador del profesor
models/v1/                           Matrices .npz, vectorizadores .joblib, manifest
tools/evaluador_profesor/            Script de evaluación del curso (sin modificar)
docs/reporte.pdf                     Reporte final (PDF)
docs/reporte_etapa1.docx             Reporte en Word (editable)
docs/GUIA.md                         Explicación detallada del proceso
tests/test_retrieval.py              Pruebas
```

---

<a id="etapa-2"></a>

# Etapa II — Análisis de sentimiento supervisado

Clasificación de cada reseña como **positive** o **negative** con aprendizaje automático tradicional (scikit-learn), sin LLMs ni modelos generativos. Se reutilizó el mismo corpus de 492 reseñas, con los mismos `review_id` y sin modificar el benchmark de la Etapa I. El reporte completo está en [`docs/reporte_etapa2.pdf`](docs/reporte_etapa2.pdf).

## Resultado

| | Modelo | Configuración | Macro-F1 |
|---|---|---|---|
| Selección en dev (C014) | LinearSVC | Tokenización y minúsculas, representación binaria (1,2), `C=0.1` | 0.7432 |
| **Test (evaluación única, reentrenado con train+dev)** | LinearSVC | Igual | **0.7421** |

En dev, MultinomialNB (C030, lemas + negación) obtuvo 0.7432 y LogisticRegression (C008) 0.7428. Se registraron 58 experimentos.

## Dónde está cada entregable (sección 11 de la Etapa II)

| Entregable | Archivo | Notas |
|---|---|---|
| **Código con Pipelines** | [`src/sentiment_labels.py`](src/sentiment_labels.py), [`src/sentiment_features.py`](src/sentiment_features.py), [`src/sentiment_experiments.py`](src/sentiment_experiments.py), [`src/sentiment_final.py`](src/sentiment_final.py), [`src/sentiment_incremental.py`](src/sentiment_incremental.py), [`src/sentiment_app.py`](src/sentiment_app.py) | Etiquetas y particiones · preprocesamiento y léxicos · experimentos · evaluación final · impacto incremental · interfaz |
| Entorno, semillas y versiones | [`requirements.txt`](requirements.txt), [`data/stage2/environment.json`](data/stage2/environment.json), [`data/stage2/split_report.txt`](data/stage2/split_report.txt) | Semilla 0 en particiones, validación cruzada y modelos |
| **`labeled_documents.tsv`** | [`data/stage2/labeled_documents.tsv`](data/stage2/labeled_documents.tsv) | `document_id, review, text, rating, label, split` + metadatos. `rating` 1 = positive, 0 = negative |
| Revisión manual de etiquetas | [`data/stage2/label_audit_sample.tsv`](data/stage2/label_audit_sample.tsv) | 50 reseñas: 30 con señales contradictorias y 20 de control |
| **`experiments.tsv`** | [`data/stage2/experiments.tsv`](data/stage2/experiments.tsv) | Bitácora completa: normalización, representación, mejora, desbalance, clasificador, hiperparámetros, macro-F1 en CV y en dev, decisión |
| **`classification_predictions.tsv`** | [`data/stage2/classification_predictions.tsv`](data/stage2/classification_predictions.tsv) | Dev: mejor configuración de cada modelo. Test: `experiment_id = test` |
| **`classification_metrics.tsv`** | [`data/stage2/classification_metrics.tsv`](data/stage2/classification_metrics.tsv) | Accuracy, macro P/R/F1, métricas por clase y matriz de confusión |
| Reportes por clase y matrices de confusión | [`data/stage2/dev_reports.txt`](data/stage2/dev_reports.txt), [`data/stage2/test_report.txt`](data/stage2/test_report.txt) | |
| Errores de dev | [`data/stage2/dev_errors.tsv`](data/stage2/dev_errors.tsv) | El análisis de los 19 errores del modelo seleccionado está en la sección 10 del reporte |
| Impacto incremental de cada preprocesamiento | [`data/stage2/incremental_ablation.tsv`](data/stage2/incremental_ablation.tsv), [`data/stage2/leave_one_out.tsv`](data/stage2/leave_one_out.tsv), [`data/stage2/incremental_summary.txt`](data/stage2/incremental_summary.txt) | Cadena acumulativa con prueba t corregida (Nadeau y Bengio) y ablación "dejar uno fuera" |
| Corpus después de cada preprocesamiento | [`data/stage2/variants/`](data/stage2/variants) | `INDEX.tsv` y `examples.txt` |
| Recursos lingüísticos | [`resources/lexicons/`](resources/lexicons) y sección 6 del reporte | SEL, LIWC 2007 (no se publica por su licencia), léxico de emojis, negación, ortografía y repeticiones |
| Modelo final | [`models/sentiment/final_pipeline.joblib`](models/sentiment/final_pipeline.joblib), [`models/sentiment/final_config.json`](models/sentiment/final_config.json) | Reentrenado con train+dev |
| Sentimiento predicho del corpus | [`data/stage2/predicted_sentiment.tsv`](data/stage2/predicted_sentiment.tsv) | `in_sample = no` solo en las reseñas de test |
| **Reporte** | [`docs/reporte_etapa2.pdf`](docs/reporte_etapa2.pdf), [`docs/reporte_etapa2.docx`](docs/reporte_etapa2.docx) | |

## Comandos de la Etapa II

| Tarea | Comando |
|---|---|
| Etiquetas y particiones 70/15/15 (ya generadas) | `python main.py labels` |
| Ver los preprocesamientos y rasgos de léxico de un texto | `python main.py features --text "No es nada bueno :("` |
| Experimentos en train y dev (ya ejecutados) | `python main.py experiments` |
| Evaluación única en test (ya ejecutada; queda bloqueada) | `python main.py final-test` |
| Impacto incremental de cada preprocesamiento | `python main.py incremental` |
| **Buscar mostrando el sentimiento predicho** | `python main.py search --query "mala optimización y bajos FPS"` |
| **Buscar solo opiniones negativas o positivas** | `python main.py search --query "el juego tiene muchos errores" --sentimiento negativo` |
| Predecir el sentimiento del corpus o de una reseña nueva | `python main.py sentiment predict` · `python main.py sentiment predict --text "No lo recomiendo"` |
| Métricas por clase y matrices de confusión | `python main.py sentiment metrics` |
| Bitácora de experimentos | `python main.py sentiment experiments --stage B --top 15` |
| Errores representativos | `python main.py sentiment errors --split dev -n 10` |
| Pruebas | `python -m pytest -q tests` |

`labels`, `experiments` y `final-test` se niegan a repetirse para proteger el protocolo (particiones fijas y test usado una sola vez). `resources/lexicons/LIWC2007.dic` no se incluye en el repositorio por su licencia.

---

<a id="etapa-3"></a>

# Etapa III — Recuperación semántica y ajuste fino de un Transformer

| Tarea | Modelo | Comparación |
|---|---|---|
| **A. Recuperación con embeddings** | `intfloat/multilingual-e5-small` (sin ajuste fino), prefijos `query:` / `passage:` | Mejor configuración léxica de la Etapa I (`review \| unigram \| tfidf`) con las 15 consultas y los qrels congelados |
| **B. Ajuste fino supervisado** | `distilbert/distilbert-base-multilingual-cased` + cabeza de clasificación (`AutoModelForSequenceClassification` + `Trainer`) | Mejor clasificador de la Etapa II (LinearSVC C014) en la misma partición de test |

## Resultados de la Etapa III

**Tarea A (15 consultas, promedios):**

| Sistema | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| Etapa I mejor (`review \| unigram \| tfidf`) | **0.273** | **0.228** | **0.248** | 0.591 | 0.274 |
| A1 · Embeddings `multilingual-e5-small` (versión 1) | 0.147 | 0.122 | 0.133 | 0.292 | 0.136 |
| A2 · e5-small + ventanas con traslape, mejor ventana | 0.187 | 0.156 | 0.170 | 0.360 | 0.177 |
| A3 · `multilingual-e5-base` + traslape, mejor ventana | 0.260 | 0.217 | 0.236 | **0.691** | **0.301** |
| A4 · `BAAI/bge-m3` (hasta 8,192 tokens) | 0.173 | 0.144 | 0.158 | 0.417 | 0.175 |

La versión 1 (A1) no supera a la Etapa I (solo mejora Q05) por el sesgo hacia reseñas largas al promediar fragmentos y por los juicios de relevancia incompletos. Con las mejoras sugeridas por el profesor (`python main.py embeddings-variants`), tomar la mejor ventana con traslape corrige el sesgo (A2) y un modelo más potente (A3, e5-base) supera a la Etapa I en nDCG@10 y MRR, sobre todo en consultas medias y difíciles. Como las variantes se midieron con las mismas 15 consultas de evaluación, se reportan todas y A1 se mantiene como resultado oficial (reporte, secciones 3.4 y 3.5).

**Tarea B (misma partición de test, 74 reseñas):**

| Modelo | Dev macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Etapa II mejor (LinearSVC C014) | **0.7432** | 0.7432 | 0.7421 |
| Ajuste fino FT03 (DistilBERT multilingüe, lr 3e-5, 5 épocas) | 0.7295 | **0.7703** | **0.7702** |
| Ajuste fino FT04 (igual que FT03 con parada temprana: mejor época 4 de 6) | **0.7692** | sin evaluar | sin evaluar |

El ajuste fino mejora en test (sobre todo la clase negativa), pero la diferencia no es concluyente (McNemar p = 0.85; en dev el orden es el contrario). FT04, sugerido por el profesor, revisa el macro-F1 en dev época por época y se detiene cuando deja de mejorar: el mejor punto es la época 4 (dev 0.769) y desde la época 5 el modelo sobreajusta. Se hizo después de evaluar test, así que solo tiene resultados en dev (`python main.py early-stopping`).

📄 **Reporte Etapa III:** [`docs/reporte_etapa3.pdf`](docs/reporte_etapa3.pdf)

## Protocolo

- **Mismos datos:** 492 reseñas con los mismos IDs; particiones train/dev/test (344/74/74) y etiquetas de la Etapa II (`rating=0 → negative`, `rating=1 → positive`). El `rating` es solo metadato, nunca entrada.
- **Embeddings:** texto original de la reseña (sin stemming, stopwords ni lematización). Reseñas de más de 512 tokens: fragmentos de ≤ 512 tokens, promedio de sus vectores y renormalización (un vector por documento).
- **Ajuste fino:** `max_length` 256 (truncado a la derecha, relleno dinámico por lote), lote 16, semilla 42, AdamW con decaimiento 0.01 y calentamiento del 10 %. FT01 = lr 2e-5 / 2 épocas, FT02 = lr 3e-5 / 3 épocas, FT03 = lr 3e-5 / 5 épocas (seleccionado). Selección por macro-F1 en dev; se conserva el checkpoint seleccionado (entrenado con train) y test se evalúa **una sola vez** (`data/stage3/final_test_done.json`).
- **Métricas:** las mismas definiciones de la Etapa I (`src/benchmark.py`: P/R/F1/RR con relevancia > 0, nDCG con ganancia 2^rel − 1) y de la Etapa II (accuracy, macro-P/R/F1, F1 por clase, matriz de confusión).

## Cómo correrla

La forma más sencilla es el cuaderno [`notebooks/etapa3_colab.ipynb`](notebooks/etapa3_colab.ipynb) en Google Colab con GPU T4 (clona el repo, instala dependencias, corre todo y descarga los resultados). En local:

| Comando | Qué hace |
|---|---|
| `python main.py embeddings index` | Un vector por documento → `models/stage3/embeddings.npy` |
| `python main.py embeddings benchmark` | Top-10 de las 15 consultas, métricas y comparación con la Etapa I |
| `python main.py search --engine semantic --query "..."` | Búsqueda semántica (Top-10 con ID y coseno); `--engine lexical` usa la Etapa I; también `--qid Q11` o `--nivel 3` |
| `python main.py finetune` | FT01–FT03 con train, evaluación en dev y selección |
| `python main.py finetune-test` | Evaluación única en test y comparación con la Etapa II |
| `python main.py embeddings-variants` | Tarea A: A1 (versión 1), A2 traslape, A3 e5-base y A4 bge-m3 con el mismo benchmark |
| `python main.py early-stopping` | FT04: hasta 10 épocas; se detiene si el macro-F1 en dev deja de mejorar 2 épocas seguidas |
| `python main.py classify --text "..."` / `--id 57` | Clase predicha por el modelo ajustado para un texto nuevo o una reseña del corpus |
| `python main.py stage3` | Resumen: comparación de recuperación y métricas de clasificación |

El checkpoint ajustado (~520 MB) no se sube a GitHub por su tamaño; para usar `classify` se descomprime `stage3_modelo.zip` (carpeta `PLN_Etapa3` del Drive del equipo) en la raíz del repo (queda en `models/stage3/finetuned/`) o se reentrena con `python main.py finetune` (mismo script, semilla y datos).

## Dónde está cada entregable (sección 11 de la Etapa III)

| Entregable | Archivo |
|---|---|
| Rankings con embeddings | [`data/stage3/embeddings_rankings.tsv`](data/stage3/embeddings_rankings.tsv) |
| Comparación por consulta y promedios | [`data/stage3/retrieval_comparison.tsv`](data/stage3/retrieval_comparison.tsv), [`data/stage3/retrieval_averages.tsv`](data/stage3/retrieval_averages.tsv) |
| Casos por consulta (mejora / empeora) | [`data/stage3/retrieval_cases.tsv`](data/stage3/retrieval_cases.tsv) |
| Experimentos de ajuste fino | [`data/stage3/fine_tuning_experiments.tsv`](data/stage3/fine_tuning_experiments.tsv), [`data/stage3/fine_tuning_details.json`](data/stage3/fine_tuning_details.json) |
| Predicciones finales en test | [`data/stage3/classification_predictions.tsv`](data/stage3/classification_predictions.tsv) |
| Métricas (dev del seleccionado y test) | [`data/stage3/classification_metrics.tsv`](data/stage3/classification_metrics.tsv), [`data/stage3/classification_comparison.tsv`](data/stage3/classification_comparison.tsv) |
| Errores en test y cambios frente a la Etapa II | [`data/stage3/test_errors.tsv`](data/stage3/test_errors.tsv), [`data/stage3/test_changes.tsv`](data/stage3/test_changes.tsv) |
| Variantes de la Tarea A (A1 a A4) | [`data/stage3/embeddings_variants_averages.tsv`](data/stage3/embeddings_variants_averages.tsv), [`data/stage3/embeddings_variants_metrics.tsv`](data/stage3/embeddings_variants_metrics.tsv), [`data/stage3/embeddings_variants_rankings.tsv`](data/stage3/embeddings_variants_rankings.tsv), [`data/stage3/embeddings_variants_run.json`](data/stage3/embeddings_variants_run.json) |
| Parada temprana época por época (FT04) | [`data/stage3/early_stopping_epochs.tsv`](data/stage3/early_stopping_epochs.tsv), [`data/stage3/early_stopping_summary.json`](data/stage3/early_stopping_summary.json) |
| Longitud en tokens y truncado | [`data/stage3/token_lengths.tsv`](data/stage3/token_lengths.tsv) |
| Diagnóstico posterior de agregación (no cambia el sistema) | [`tools/diag_agregacion_embeddings.py`](tools/diag_agregacion_embeddings.py) |
| Entorno, versiones, GPU y tiempos | [`models/stage3/embeddings_meta.json`](models/stage3/embeddings_meta.json), [`data/stage3/fine_tuning_details.json`](data/stage3/fine_tuning_details.json), [`data/stage3/final_test_done.json`](data/stage3/final_test_done.json) |
| Código | [`src/stage3_common.py`](src/stage3_common.py), [`src/stage3_embeddings.py`](src/stage3_embeddings.py), [`src/stage3_finetune.py`](src/stage3_finetune.py), [`src/stage3_final.py`](src/stage3_final.py), [`src/stage3_app.py`](src/stage3_app.py), [`src/stage3_early_stopping.py`](src/stage3_early_stopping.py), [`src/stage3_embeddings_variants.py`](src/stage3_embeddings_variants.py), [`notebooks/etapa3_colab.ipynb`](notebooks/etapa3_colab.ipynb) |

