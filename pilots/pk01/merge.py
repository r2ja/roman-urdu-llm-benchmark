"""Summarize private Bol Chaal exports without publishing individual answers."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from uuid import UUID

items = json.loads(Path(__file__).with_name("items.json").read_text("utf8"))
actions = set("balance authenticate lookup review no_action clarify human unsure".split())


def merge(exports):
    seen = set()
    rows = {str(item["id"]): [] for item in items}
    for doc in exports:
        uid = UUID(doc["reviewer"])
        if uid in seen or doc["pilot"] != "pk01" or doc["answers"].keys() != rows.keys():
            raise ValueError("Duplicate reviewer, wrong pilot or missing IDs")
        seen.add(uid)
        for key, answer in doc["answers"].items():
            if answer is None:
                continue
            amount, score = answer["amount"], answer["score"]
            if (type(score) is not int or not 1 <= score <= 5
                    or answer["action"] not in actions
                    or amount is not None and (type(amount) is not int or not 0 <= amount < 10**9)):
                raise ValueError(f"Invalid response for item {key}")
            rows[key].append((answer["action"], amount, score))
    for key, votes in rows.items():
        counts = Counter((a, p) for a, p, _ in votes)
        ratings = [r for _, _, r in votes]
        yield dict(id=int(key), rated=len(votes), skips=len(seen)-len(votes),
                   median=median(ratings) if ratings else None,
                   wording_review=any(r <= 2 for r in ratings),
                   route_consensus=len(votes) >= 3 and len(counts) == 1 and votes[0][0] != "unsure",
                   votes=[dict(action=a, amount=p, n=n) for (a,p), n in counts.items()])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    files = sorted(folder.glob("pk01-*.json"))
    if not files:
        sys.exit("No pk01-*.json exports found")
    print(json.dumps(list(merge(json.loads(f.read_text("utf8")) for f in files)), indent=2))
