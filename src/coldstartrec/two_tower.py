import torch
from torch import nn
from torch.nn import functional as F


class TwoTower(nn.Module):
    """Trainable projection shared by target items and items in user histories."""

    def __init__(self, input_dim, embedding_dim=128, dropout=0.1, temperature=0.07):
        super().__init__()
        self.item_tower = nn.Sequential(
            nn.Linear(input_dim, embedding_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )
        self.recency = nn.Parameter(torch.tensor(0.1))
        self.log_temperature = nn.Parameter(torch.tensor(float(temperature)).log())

    def encode_items(self, features):
        return F.normalize(self.item_tower(features), dim=-1)

    def encode_users(self, history_features, mask):
        item_vectors = self.encode_items(history_features)
        positions = torch.arange(history_features.shape[1], device=history_features.device).float()
        weights = torch.softmax(self.recency * positions.masked_fill(~mask, -torch.inf), dim=1)
        return F.normalize((item_vectors * weights[..., None]).sum(1), dim=-1)

    def contrastive_loss(self, history_features, history_mask, target_features, target_groups=None):
        users = self.encode_users(history_features, history_mask)
        targets = self.encode_items(target_features)
        temperature = self.log_temperature.exp().clamp(0.01, 1)
        logits = users @ targets.T / temperature
        if target_groups is None:
            labels = torch.arange(len(users), device=users.device)
            return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        positive = target_groups[:, None].eq(target_groups[None, :]).float()
        user_loss = (
            -(F.log_softmax(logits, 1) * positive / positive.sum(1, keepdim=True)).sum(1).mean()
        )
        item_loss = (
            -(F.log_softmax(logits.T, 1) * positive.T / positive.T.sum(1, keepdim=True))
            .sum(1)
            .mean()
        )
        return (user_loss + item_loss) / 2


def collate_examples(examples, item_ids, features, max_history=20):
    lookup = {item_id: index for index, item_id in enumerate(item_ids)}
    valid = [
        row
        for row in examples
        if row["target"] in lookup and any(item in lookup for item in row["history"])
    ]
    if not valid:
        raise ValueError("No examples align with the item catalog")
    histories, masks, targets, target_groups = [], [], [], []
    group_ids = {
        item_id: index for index, item_id in enumerate(sorted({row["target"] for row in valid}))
    }
    for row in valid:
        indices = [lookup[item] for item in row["history"] if item in lookup][-max_history:]
        padding = max_history - len(indices)
        histories.append(
            torch.cat([torch.zeros((padding, features.shape[1])), features[indices].float()])
        )
        masks.append(torch.tensor([False] * padding + [True] * len(indices)))
        targets.append(features[lookup[row["target"]]].float())
        target_groups.append(group_ids[row["target"]])
    return (
        torch.stack(histories),
        torch.stack(masks),
        torch.stack(targets),
        torch.tensor(target_groups),
    )
