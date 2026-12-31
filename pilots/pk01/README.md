# Bol Chaal | Pakistan Language & Agent Benchmark

[Open the volunteer pilot](https://bol-chaal-pilot.scholarlyfir128.chatgpt.site)

Pilot 01 uses 16 synthetic development messages from the Pakistan Banking AI Lab language pilot. Each of eight scenarios has a Roman Urdu and a mixed English variant. IDs match the original review sheet. These public prompts test perceived naturalness, next-action selection and amount extraction. They cannot establish national language coverage or real tool execution. No model or API is needed.

## Run one review round

Invite 3–5 Pakistani speakers who use Roman Urdu regularly. Allow 10–15 minutes each. Ask them to work independently on separate devices, skip unfamiliar items, and privately return one downloaded JSON each. Only collect voluntary contributions. Keep rewrites private unless separately cleared for release. The site stores answers locally until cleared. Use the clear button on shared devices after saving.

Run from this directory with Python 3.10+ and a private folder outside Git.

    python merge.py /path/to/exports

Review skips, disagreements, uncertain labels and low naturalness ratings. Identical reviewer IDs are rejected. Confirm independence separately. Three or more unanimous non-uncertain action and amount votes flag consensus for review. No automatic promotion. Check the original draft key after collecting judgments and ask a banking operations reviewer to resolve policy issues. Re-review changed messages.

## Offline routing evaluation

    python score.py /private/adjudicated.json /private/predictions.json

Both files map string item IDs to objects like {"action":"clarify","amount":null}. Use whole PKR or explicit null. Actions are balance, authenticate, lookup, review, no_action, clarify and human. Use the same mock policy as the form. Supply only message and signed-in state as per-item model inputs. Missing responses count against the denominator. The script reports counts by register and overall, including signed-out reads and nonempty responses that mismatch a no-action reference. Inspect failures individually.

Keep exports, keys, raw chats, private links and credentials outside Git. Use fresh, consented, contributor-disjoint scenarios for a future held-out evaluation. Separate scripts and language varieties, recruit native reviewers before adding regional languages, and test actual agent calls only in a simulated environment.
