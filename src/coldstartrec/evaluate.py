import argparse
import json
import math


def metrics(recommended, relevant, catalog_size=None, categories=None, k=10):
    top = recommended[:k]
    relevant = set(relevant)
    hits = [int(item in relevant) for item in top]
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    result = {
        f"recall@{k}": sum(hits) / max(len(relevant), 1),
        f"ndcg@{k}": dcg / ideal if ideal else 0.0,
        f"hitrate@{k}": float(any(hits)),
    }
    if catalog_size:
        result["coverage"] = len(set(top)) / catalog_size
    if categories and len(top) > 1:
        pairs = [(a, b) for i, a in enumerate(top) for b in top[i + 1 :]]
        result["diversity"] = sum(categories.get(a) != categories.get(b) for a, b in pairs) / len(
            pairs
        )
    return result


def evaluate_users(predictions, catalog, new_items=None, k=10):
    """Aggregate ranking metrics correctly across users, including global catalog coverage."""
    categories = {item.item_id: item.category for item in catalog}
    per_user = [
        metrics(row["recommended"], [row["target"]], categories=categories, k=k)
        for row in predictions
    ]
    result = {key: sum(row[key] for row in per_user) / len(per_user) for key in per_user[0]}
    all_recommended = {item for row in predictions for item in row["recommended"][:k]}
    result["coverage"] = len(all_recommended) / len(catalog)
    new_items = set(new_items or [])
    cold = [row for row in predictions if row["target"] in new_items]
    result[f"new_item_recall@{k}"] = (
        sum(row["target"] in row["recommended"][:k] for row in cold) / len(cold) if cold else None
    )
    result["new_item_users"] = len(cold)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", help="JSONL with recommended and relevant")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.predictions)]
    values = [metrics(row["recommended"], row["relevant"], k=args.k) for row in rows]
    print({key: sum(v[key] for v in values) / len(values) for key in values[0]})


if __name__ == "__main__":
    main()
