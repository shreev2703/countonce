"""SparseCount benchmark package (A11): loaders, metrics, submission schema, evaluator, baselines.

    python -m bench.sparsecount.evaluate submission.json [--split test]

Ground truth for the committed sets needs no ``data/``: SparseCount-Synth GT is
``configs/sparsecount/gt_counts.csv`` (one row per manifest scene) and FruitNeRF GT is the
published hand/object count in ``bench.datasets.fruitnerf.BUILTIN_GT``. Fuji images are never used.
"""
