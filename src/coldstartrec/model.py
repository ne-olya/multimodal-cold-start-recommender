import json
from pathlib import Path

import numpy as np

from .embeddings import normalize


class Recommender:
    def __init__(self, item_ids, embeddings, metadata=None):
        self.item_ids = np.asarray(item_ids)
        self.embeddings = normalize(embeddings)
        self.metadata = metadata or {}
        self.faiss_index = None
        try:
            import faiss

            self.faiss_index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.faiss_index.add(self.embeddings)
        except ImportError:
            pass

    def user_vector(self, history, weights=None):
        lookup = {item_id: i for i, item_id in enumerate(self.item_ids)}
        indices = [lookup[item] for item in history if item in lookup]
        if not indices:
            raise ValueError("History contains no catalog items")
        values = self.embeddings[indices]
        weights = np.ones(len(values)) if weights is None else np.asarray(weights)[-len(values) :]
        return normalize(np.average(values, axis=0, weights=weights))

    def recommend(self, history, k=10, exclude_seen=True, diversity_lambda=0.0):
        user = self.user_vector(history)
        scores = self.embeddings @ user
        if exclude_seen:
            scores[np.isin(self.item_ids, history)] = -np.inf
        candidates, selected = set(np.argsort(-scores)[: max(k * 10, k)]), []
        while candidates and len(selected) < k:
            best = max(
                candidates,
                key=lambda i: (
                    scores[i]
                    - diversity_lambda
                    * max([float(self.embeddings[i] @ self.embeddings[j]) for j in selected] or [0])
                ),
            )
            selected.append(best)
            candidates.remove(best)
        return [(str(self.item_ids[i]), float(scores[i])) for i in selected]

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "item_embeddings.npy", self.embeddings)
        if self.faiss_index is not None:
            import faiss

            faiss.write_index(self.faiss_index, str(directory / "index.faiss"))
        (directory / "items.json").write_text(
            json.dumps(self.item_ids.tolist(), ensure_ascii=False)
        )
        (directory / "metadata.json").write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2)
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        return cls(
            json.loads((directory / "items.json").read_text()),
            np.load(directory / "item_embeddings.npy"),
            json.loads((directory / "metadata.json").read_text()),
        )
