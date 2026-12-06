"""
Interfaz del proyecto (sección 10: comandos claramente separados).

    python main.py collect --member kevin      # 1. Recolección / actualización del corpus
    python main.py merge                       #    Unir lo de los 3 -> opinions_raw_corpus.tsv
    python main.py normalize                   # 2. Normalización -> opinions_normalized_corpus.tsv
    python main.py vectorize                  # 3. Doce representaciones VSM
    python main.py search --query "juego con errores" --content review --features unigram --weight tfidf (Ejemplo)
    python main.py search --nivel 1 --features unigram --weight tfidf   # las 5 consultas de un nivel
    python main.py benchmark                  # 4. Benchmark y métricas
    python main.py casos [--nivel 1|2|3 | --por-nivel]
                                               #    Mejores y peores (salida del evaluador oficial)
    python main.py demo [--id 416 | --text "..." | --stats]
                                               #    Demostración de la normalización

  Etapa II (análisis de sentimiento)
    python main.py labels                      # Etiquetas y particiones 70/15/15
    python main.py features --text "..."       # Preprocesamientos y rasgos de léxico de un texto
    python main.py experiments                 # Experimentos (solo train y dev)
    python main.py final-test                  # Evaluación única en test
    python main.py incremental                 # Impacto incremental de cada preprocesamiento
    python main.py sentiment predict|metrics|experiments|errors
    python main.py search --query "..." --sentimiento negativo

  Etapa III (embeddings y ajuste fino de un Transformer)
    python main.py embeddings index            # un vector por documento (multilingual-e5-small)
    python main.py embeddings benchmark        # 15 consultas y comparación con la mejor Etapa I
    python main.py search --engine semantic --query "..."   # o --engine lexical (Etapa I)
    python main.py finetune                    # FT01-FT03 con train, selección por macro-F1 en dev
    python main.py finetune-test               # evaluación única en test y comparación con la Etapa II
    python main.py early-stopping              # FT04: hasta 10 épocas, se detiene si dev macro-F1 deja de mejorar
    python main.py embeddings-variants         # Tarea A: traslapes y modelos más potentes (A1-A4)
    python main.py classify --text "..." | --id 57
    python main.py stage3                      # resumen de recuperación y clasificación

Cada comando solo llama al script correspondiente en src/, que también se
puede ejecutar por separado.
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
COMMANDS = {
    "collect": "collect_steam.py",
    "merge": "merge_corpus.py",
    "normalize": "normalize.py",
    "demo": "demo_normalize.py",
    "vectorize": "vectorize.py",
    "search": "retrieve.py",
    "benchmark": "benchmark.py",
    "casos": "best_worst.py",
    # Etapa II
    "labels": "sentiment_labels.py",
    "features": "sentiment_features.py",
    "experiments": "sentiment_experiments.py",
    "final-test": "sentiment_final.py",
    "sentiment": "sentiment_app.py",
    "incremental": "sentiment_incremental.py",
    # Etapa III
    "embeddings": "stage3_embeddings.py",
    "finetune": "stage3_finetune.py",
    "finetune-test": "stage3_final.py",
    "early-stopping": "stage3_early_stopping.py",
    "embeddings-variants": "stage3_embeddings_variants.py",
    "classify": ("stage3_app.py", "classify"),
    "stage3": ("stage3_app.py", "summary"),
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        sys.exit(1)
    script, extra = COMMANDS[sys.argv[1]], sys.argv[2:]
    if isinstance(script, tuple):
        script, *prefix = script
        extra = [*prefix, *extra]
    sys.exit(subprocess.call([sys.executable, str(SRC / script), *extra]))


if __name__ == "__main__":
    main()
