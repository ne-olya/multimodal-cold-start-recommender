import argparse
from pathlib import Path

import yaml

from .catalog import load_catalog
from .embeddings import ClipItemEncoder
from .model import Recommender


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    items = load_catalog(cfg["catalog"])
    encoder = ClipItemEncoder(cfg["model"]["clip"], cfg["model"]["weights"])
    embeddings = encoder.encode_items(items, cfg["fusion"])
    metadata = {
        item.item_id: {
            "title": item.title,
            "category": item.category,
            "image_path": item.image_path,
            "is_new": item.is_new,
        }
        for item in items
    }
    Recommender([item.item_id for item in items], embeddings, metadata).save(cfg["output"])


if __name__ == "__main__":
    main()
