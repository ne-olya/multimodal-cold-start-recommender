import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Item:
    item_id: str
    title: str
    description: str
    category: str
    image_path: str
    is_new: bool = False


def load_catalog(path: str | Path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [
        Item(
            row["item_id"],
            row["title"],
            row.get("description", ""),
            row["category"],
            row["image_path"],
            row.get("is_new", "false").lower() in {"1", "true", "yes"},
        )
        for row in rows
    ]


def load_interactions(path: str | Path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [{**row, "weight": float(row.get("weight", 1.0))} for row in rows]
