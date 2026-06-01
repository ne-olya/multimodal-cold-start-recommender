import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="reports/results.csv")
    parser.add_argument("--output", default="assets/recommender-results.png")
    args = parser.parse_args()
    data = pd.read_csv(args.input).dropna(how="all")
    metrics = [
        name
        for name in ("recall_at_10", "ndcg_at_10", "hitrate_at_10", "new_item_recall_at_10")
        if name in data
    ]
    if data.empty or not metrics:
        raise SystemExit("Сначала выполните offline-эксперименты и заполните reports/results.csv")
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    data.set_index("experiment")[metrics].plot.bar(
        ax=axes[0], color=["#1b998b", "#f4b942", "#e84855", "#5b5f97"][: len(metrics)]
    )
    axes[0].set(title="Ranking quality", ylabel="Значение", ylim=(0, 1))
    axes[0].tick_params(axis="x", rotation=20)
    data.set_index("experiment")[["coverage", "diversity"]].plot.bar(
        ax=axes[1], color=["#2d7dd2", "#97cc04"]
    )
    axes[1].set(title="Охват и разнообразие", ylabel="Значение", ylim=(0, 1))
    axes[1].tick_params(axis="x", rotation=20)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


if __name__ == "__main__":
    main()
