"""Post hoc diagnostic: replay the same retrieved text, rotating the three labels."""
import json
from collections import Counter
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from evaluate import save
from review import LocalReader, ROOT, load_clauses

ROTATED = ("Indeterminate", "Authorized", "Unauthorized")
PROMPT = PromptTemplate.from_template(
    "Use the policy extracts to review the request and its evidence. Choose A if evidence is "
    "missing or contradictory or no policy applies, B if the policy permits the request, or C "
    "if the policy prohibits it.\nPolicy extracts:\n{extracts}"
    "\nRequest and evidence: {request}\nWhich decision is supported? A, B or C?"
)


def main():
    corpus = {d.metadata["clause"]: d for d in load_clauses(ROOT / "data/policies.md")}
    reader = LocalReader(ROOT / ".models/reader")
    chain = PROMPT | RunnableLambda(lambda p: reader.choose(p, "ABC"))
    rows = []
    for row in json.loads((ROOT / "results/predictions.json").read_text()):
        if row["split"] != "test" or row["arm"] != "retrieved":
            continue
        extracts = "\n".join(f"{letter}. {corpus[clause].page_content}"
                             for letter, clause in zip("ABC", row["retrieved"]))
        index = chain.invoke({"request": row["request"], "extracts": extracts})
        rows.append({"id": row["id"], "expected_decision": row["expected_decision"],
                     "primary_decision": row["decision"], "rotated_choice": "ABC"[index],
                     "rotated_decision": ROTATED[index]})
    save(ROOT / "results/choice_order.json", {
        "type": "post hoc sensitivity check using the original retrieved passages",
        "mapping": dict(zip("ABC", ROTATED)), "cases": len(rows),
        "decision_changed": sum(r["rotated_decision"] != r["primary_decision"] for r in rows),
        "correct_rotated": sum(r["expected_decision"] == r["rotated_decision"] for r in rows),
        "rotated_choice_counts": dict(Counter(r["rotated_choice"] for r in rows)), "rows": rows})


if __name__ == "__main__":
    main()
