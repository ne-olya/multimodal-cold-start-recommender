import argparse
import json
from pathlib import Path

from .catalog import load_catalog, load_interactions
from .evaluate import evaluate_users
from .model import Recommender
from .temporal import assert_no_temporal_leakage, temporal_leave_last_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="artifacts/default")
    parser.add_argument("--catalog", default="data/items.csv")
    parser.add_argument("--interactions", default="data/interactions.csv")
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", default="reports/offline.json")
    args = parser.parse_args()
    catalog = load_catalog(args.catalog)
    interactions = load_interactions(args.interactions)
    examples = temporal_leave_last_out(interactions, args.cutoff)
    assert_no_temporal_leakage(examples, interactions)
    model = Recommender.load(args.artifacts)
    predictions = []
    for row in examples:
        try:
            recommended = [item for item, _ in model.recommend(row["history"], args.k)]
        except ValueError:
            continue
        predictions.append({**row, "recommended": recommended})
    new_items = [item.item_id for item in catalog if item.is_new]
    metrics = evaluate_users(predictions, catalog, new_items, args.k)
    result = {
        "cutoff": args.cutoff,
        "users": len(predictions),
        "metrics": metrics,
        "predictions": predictions,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
