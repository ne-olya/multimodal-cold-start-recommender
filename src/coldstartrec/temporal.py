from collections import defaultdict
from datetime import datetime, timezone


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def temporal_leave_last_out(interactions, cutoff=None, min_history=2):
    """Build histories using only events before each user's last event."""
    cutoff = parse_time(cutoff) if isinstance(cutoff, str) else cutoff
    by_user = defaultdict(list)
    first_seen = {}
    for row in interactions:
        event_time = parse_time(row["timestamp"])
        enriched = {**row, "_time": event_time}
        by_user[row["user_id"]].append(enriched)
        first_seen[row["item_id"]] = min(first_seen.get(row["item_id"], event_time), event_time)
    examples = []
    for user_id, rows in by_user.items():
        rows.sort(key=lambda row: row["_time"])
        if len(rows) < min_history + 1:
            continue
        target = rows[-1]
        history = [row["item_id"] for row in rows[:-1]]
        examples.append(
            {
                "user_id": user_id,
                "history": history,
                "target": target["item_id"],
                "target_time": target["_time"].isoformat(),
                "target_is_new": bool(cutoff and first_seen[target["item_id"]] >= cutoff),
            }
        )
    return examples


def assert_no_temporal_leakage(examples, interactions):
    times = {(row["user_id"], row["item_id"]): parse_time(row["timestamp"]) for row in interactions}
    for example in examples:
        target_time = parse_time(example["target_time"])
        if any(times[(example["user_id"], item)] >= target_time for item in example["history"]):
            raise ValueError(f"Temporal leakage for user {example['user_id']}")
