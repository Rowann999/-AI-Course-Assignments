"""Check that regenerated metrics match the submitted report."""
import csv
import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
results = root / "results"
protocol = json.loads((results / "frozen_protocol.json").read_text(encoding="utf-8"))
actual = hashlib.sha256((root / "data" / "heart.csv").read_bytes()).hexdigest()
assert actual == protocol["dataset_sha256"], "Data hash mismatch"
with (results / "test_metrics.csv").open(encoding="utf-8", newline="") as handle:
    test = next(csv.DictReader(handle))
for field, expected in {"TN": 13, "FP": 17, "FN": 0, "TP": 24, "Cost": 17}.items():
    assert int(test[field]) == expected, (field, test[field], expected)
for field, expected in {"threshold": .16, "AUC": .8430555555555556,
                        "Brier": .16351590617179088}.items():
    assert math.isclose(float(test[field]), expected, abs_tol=1e-6), (field, test[field], expected)
counts = json.loads((results / "results.json").read_text(encoding="utf-8"))
assert counts["missing_total"] == 557 and counts["q"] == 20
with (results / "cv_folds.csv").open(encoding="utf-8", newline="") as handle:
    assert sum(1 for _ in csv.DictReader(handle)) == 100
assert len(list((results / "figures").glob("*.png"))) == 6
assert len(list((results / "figures").glob("*.svg"))) == 6
print("Verified: data, 100 CV rows, threshold 0.16, AUC 0.8431, confusion [[13,17],[0,24]], six figures.")
