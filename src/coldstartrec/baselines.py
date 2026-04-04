from collections import Counter, defaultdict


def popular(interactions, k=10):
    return [item for item, _ in Counter(row["item_id"] for row in interactions).most_common(k)]


def category_popular(items, interactions, history, k=10):
    by_id = {item.item_id: item for item in items}
    categories = Counter(by_id[item].category for item in history if item in by_id)
    scores = Counter(
        row["item_id"]
        for row in interactions
        if row["item_id"] in by_id and by_id[row["item_id"]].category in categories
    )
    return [item for item, _ in scores.most_common() if item not in history][:k]


def item_cooccurrence(interactions, history, k=10):
    users = defaultdict(set)
    for row in interactions:
        users[row["user_id"]].add(row["item_id"])
    scores = Counter()
    for basket in users.values():
        overlap = len(basket.intersection(history))
        if overlap:
            for item in basket - set(history):
                scores[item] += overlap
    return [item for item, _ in scores.most_common(k)]
