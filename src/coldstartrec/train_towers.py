import argparse
import json
from pathlib import Path

import torch

from .catalog import load_interactions
from .model import Recommender
from .temporal import temporal_leave_last_out
from .two_tower import TwoTower, collate_examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="artifacts/default")
    parser.add_argument("--interactions", default="data/interactions.csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--output", default="artifacts/two_tower")
    args = parser.parse_args()
    base = Recommender.load(args.artifacts)
    features = torch.from_numpy(base.embeddings)
    examples = temporal_leave_last_out(load_interactions(args.interactions))
    histories, mask, targets, target_groups = collate_examples(
        examples, base.item_ids.tolist(), features
    )
    model = TwoTower(features.shape[1], args.embedding_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    history = []
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model.contrastive_loss(histories, mask, targets, target_groups)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append({"epoch": epoch + 1, "loss": float(loss.detach())})
    model.eval()
    with torch.inference_mode():
        projected = model.encode_items(features).numpy()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    Recommender(base.item_ids, projected, base.metadata).save(output)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": features.shape[1],
            "embedding_dim": args.embedding_dim,
        },
        output / "two_tower.pt",
    )
    (output / "training_history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
