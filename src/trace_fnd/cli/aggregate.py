from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev, stdev

from sklearn.metrics import confusion_matrix

from trace_fnd.utils.metrics import classification_metrics


def aggregate(results: list[dict]) -> dict:
    if len(results) != 3 or any(type(r["seed"]) is not int for r in results) or len({r["seed"] for r in results}) != 3:
        raise ValueError("Expected three distinct seeds")
    if len({r["split"] for r in results}) != 1:
        raise ValueError("Splits differ")
    runs = []
    reference = None
    for result in results:
        if result["decision_rule"] != ">":
            raise ValueError("Incompatible decision rule")
        rows = result["predictions"]
        labels = [r["label"] for r in rows]
        ids = [str(r["id"]).strip() for r in rows]
        by_id = dict(zip(ids, labels))
        if len(by_id) != len(rows) or "" in by_id or any(r["id"] is None for r in rows):
            raise ValueError("Missing or duplicate sample ID")
        if reference is not None and by_id != reference:
            raise ValueError("Sample IDs or labels differ across seeds")
        reference = by_id
        probs = [r["fake_probability"] for r in rows]
        threshold = result["threshold"]
        sizes = result["batch_sizes"]
        if not sizes:
            raise ValueError("Missing batch sizes")
        scores = classification_metrics(labels, probs, threshold, batch_sizes=sizes)
        pred = [int(p > threshold) for p in probs]
        runs.append({
            "seed": result["seed"], "threshold": threshold, "temperature": result["temperature"],
            "batches": len(sizes), "last_batch": sizes[-1],
            "confusion_matrix": confusion_matrix(labels, pred, labels=[0, 1]).tolist(),
            "metrics": scores,
        })
    summary = {}
    for key in ("accuracy", "macro_f1", "batch_mean_accuracy", "batch_mean_macro_f1"):
        values = [r["metrics"][key] for r in runs]
        summary[key] = {"mean": mean(values), "population_sd": pstdev(values), "sample_sd": stdev(values)}
    return {"split": results[0]["split"], "class_counts": [labels.count(i) for i in (0, 1)],
            "runs": runs, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs=3)
    args = parser.parse_args()
    print(json.dumps(aggregate([json.loads(p.read_text(encoding="utf-8")) for p in args.files]), indent=2))


if __name__ == "__main__":
    main()
