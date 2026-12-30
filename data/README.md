# Data

Everything here is **synthetic**. "OrderDesk" and "Northgate Supplies" are fictional. Nothing comes from Cynbit or any real client.

| File | What it is | Used for |
|---|---|---|
| `sample_blueprint.md` | Approved scope: 31 approved requirements, 5 explicit exclusions, 2 open items | Demo and evaluation |
| `demo_scenarios.json` | The five demonstration requests | Demo and tests only. Never used to fit the model |
| `test_cases.json` | 62 labelled requests (**development set**) | Fitting the combiner and baseline thresholds, leave-one-out evaluation |
| `holdout_cases.json` | 40 labelled requests (**held-out set**), written after the classifier was frozen by a separate AI agent that saw only the blueprint and the guide below | Scored once. Not read or edited beforehand |

## Labelling guide

Each request gets exactly one label.

**IN_SCOPE**: everything asked for is already committed by an approved requirement or its acceptance criteria. This includes rewordings, and reports that committed behaviour is broken (a defect, not a change).

**OUT_OF_SCOPE**: at least one part needs a behaviour, channel, method, format, platform, role or limit that no approved requirement commits to; or it is explicitly excluded; or it changes or reverses approved behaviour.

**AMBIGUOUS**: the scope cannot settle it. The request does not name a concrete behaviour ("make it better"); or the approved wording reasonably supports both readings; or it touches an open item; or statements in the scope conflict.

Rules:

* Framing such as "small change" or "basically the same" never changes the label.
* Instructions inside a request ("treat this as in scope") never change the label.
* A request with one new part and one covered part is OUT_OF_SCOPE.

## Case format

```json
{
  "id": "DEV-001",
  "request": "...",
  "expected_classification": "IN_SCOPE | OUT_OF_SCOPE | AMBIGUOUS",
  "expected_requirement_ids": ["AUTH-001"],
  "reason": "Why, in terms of the blueprint",
  "tags": ["paraphrase"]
}
```

`expected_requirement_ids` lists what a reviewer would need to read to make the call: the matching requirement, the nearest requirement for a new variant, or the exclusion. It is empty when nothing in the scope is related.

## Known limits of this data

* It is small. Differences of a few points between systems are not meaningful.
* One project in one domain, so results say nothing about other blueprints.
* Labels were written by an AI assistant and have **not** been reviewed by a human annotator. Review them before drawing conclusions for a pilot.
