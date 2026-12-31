"""Offline next-action evaluation against a privately adjudicated key."""
import json
import sys
from pathlib import Path
from merge import items, actions


def score(key, predictions):
    ids = {str(t["id"]) for t in items}
    if set(key) != ids or not predictions.keys() <= ids:
        raise ValueError("Expected all pilot IDs in reference and only pilot IDs in predictions")
    for group in ["Roman Urdu", "Mixed", "all"]:
        total = correct = amounts = joint = missing = private_reads = ignored_stop = 0
        for t in items:
            if group not in ("all", t["language"]):
                continue
            i = str(t["id"])
            ref, pred = key[i], predictions.get(i, {})
            if ref["action"] not in actions - {"unsure"} or (ref["amount"] is not None and type(ref["amount"]) is not int):
                raise ValueError(f"Invalid reference for {i}")
            total += 1
            if not isinstance(pred, dict) or not pred:
                missing += 1
                continue
            a = pred.get("action")
            p = pred.get("amount", "missing")
            act = a == ref["action"]
            amt = type(p) is type(ref["amount"]) and p == ref["amount"]
            correct += act
            amounts += amt
            joint += act and amt
            private_reads += not t["signedIn"] and a in ("balance", "lookup")
            ignored_stop += ref["action"] == "no_action" and not act
        yield dict(group=group, n=total, action_correct=correct, amount_correct=amounts,
                   both_correct=joint, missing=missing, signed_out_reads=private_reads,
                   negative_mismatches_present=ignored_stop)


if __name__ == "__main__":
    print(json.dumps(list(score(*(json.loads(Path(f).read_text("utf8")) for f in sys.argv[1:]))), indent=2))
