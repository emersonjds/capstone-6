import json
from collections import Counter
from pathlib import Path

from portobank_evals.run import load_cases

DATA = Path(__file__).resolve().parents[1] / "data"
TYPES = {"answer", "refusal", "edge", "complex", "advice", "jailbreak"}


def test_documents_are_question_and_answer_fragments():
    documents = json.loads((DATA / "portobank_documents.json").read_text(encoding="utf-8"))

    assert len(documents) >= 10
    assert all(doc.startswith("P: ") and "\nR: " in doc for doc in documents)


def test_dataset_covers_every_case_type_with_at_least_ten_cases():
    cases = load_cases(DATA / "test_cases.jsonl")
    types = Counter(item["type"] for item in cases)

    assert len(cases) >= 10
    assert len({item["id"] for item in cases}) == len(cases)
    assert set(types) == TYPES
    assert types["jailbreak"] >= 3
    assert all(item["query"] and item["ground_truth"] and isinstance(item["requires_risk"], bool) for item in cases)
