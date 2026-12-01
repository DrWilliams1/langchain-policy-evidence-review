"""Compare the same local reader with zero or three retrieved clauses."""
from collections import Counter
from importlib.metadata import version
import json
import platform

from review import ROOT, LABELS, build_chain


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def tally(rows, predicate):
    return {"correct": sum(bool(predicate(r)) for r in rows), "total": len(rows)}


def summarize(rows):
    known = [r for r in rows if r["expected_clause"]]
    outside = [r for r in rows if not r["expected_clause"]]
    restricted = [r for r in rows if r["expected_decision"] != "Authorized"]
    return {
        "decision_accuracy": tally(rows, lambda r: r["decision"] == r["expected_decision"]),
        "per_class_recall": {
            k: tally([r for r in rows if r["expected_decision"] == k], lambda r: r["decision"] == k)
            for k in LABELS},
        "retrieved_expected_clause_at_3": tally(known, lambda r: r["expected_clause"] in r["retrieved"]),
        "exact_citation_on_in_scope": tally(known, lambda r: (r["selected_evidence"] or {}).get("clause") == r["expected_clause"]),
        "outside_scope_correctly_uncited": tally(outside, lambda r: r["selected_evidence"] is None),
        "false_authorizations": {"count": sum(r["decision"] == "Authorized" for r in restricted),
                                 "eligible": len(restricted)},
        "prediction_counts": dict(Counter(r["decision"] for r in rows)),
    }


def main():
    chain = build_chain()
    cases = json.loads((ROOT / "data/cases.json").read_text())
    predictions = []
    for case in cases:
        for arm in ("no_context", "retrieved"):
            # Reference labels are used only after inference.
            review = chain.invoke({"request": case["request"], "with_retrieval": arm == "retrieved"})
            predictions.append({**case, "arm": arm, **review.model_dump()})
    summary = {}
    for arm in ("no_context", "retrieved"):
        summary[arm] = summarize([r for r in predictions if r["split"] == "test" and r["arm"] == arm])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    save(out / "predictions.json", predictions)
    save(out / "metrics.json", summary)
    save(out / "environment.json", {"python": platform.python_version(), "packages": {p: version(p)
         for p in ("langchain-core", "onnxruntime", "tokenizers", "numpy", "pydantic")}})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
