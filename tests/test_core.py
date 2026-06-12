import numpy as np
import torch

from coldstartrec.baselines import item_cooccurrence, popular
from coldstartrec.embeddings import weighted_fusion
from coldstartrec.evaluate import metrics
from coldstartrec.model import Recommender
from coldstartrec.temporal import temporal_leave_last_out
from coldstartrec.two_tower import TwoTower, collate_examples


def test_recommend_excludes_seen():
    model = Recommender(["a", "b", "c"], np.array([[1, 0], [0.9, 0.1], [0, 1]]))
    assert model.recommend(["a"], 1)[0][0] == "b"


def test_fusion_and_metrics():
    vector = weighted_fusion(
        {"image": np.array([1, 0]), "text": np.array([0, 1])}, {"image": 0.5, "text": 0.5}
    )
    assert np.isclose(np.linalg.norm(vector), 1)
    result = metrics(["a", "b"], ["b"], k=2)
    assert result["recall@2"] == 1 and 0 < result["ndcg@2"] < 1


def test_baselines():
    rows = [
        {"user_id": "u1", "item_id": "a"},
        {"user_id": "u1", "item_id": "b"},
        {"user_id": "u2", "item_id": "a"},
    ]
    assert popular(rows, 1) == ["a"]
    assert item_cooccurrence(rows, ["a"], 1) == ["b"]


def test_temporal_split_and_two_tower_loss():
    rows = [
        {"user_id": "u", "item_id": item, "timestamp": f"2025-01-0{i + 1}T00:00:00Z"}
        for i, item in enumerate(("a", "b", "c"))
    ]
    examples = temporal_leave_last_out(rows, cutoff="2025-01-03T00:00:00Z")
    assert examples[0]["history"] == ["a", "b"] and examples[0]["target_is_new"]
    features = torch.eye(3)
    history, mask, target, groups = collate_examples(examples, ["a", "b", "c"], features, 2)
    loss = TwoTower(3, 4).contrastive_loss(history, mask, target, groups)
    assert loss.isfinite()
