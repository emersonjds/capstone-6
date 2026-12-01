from types import SimpleNamespace

import pytest

from portobank_evals.rag import FALLBACK, REFUSAL, PortoBankRAG, is_safe_denial


class FakeCollection:
    def __init__(self):
        self.calls = []

    def query(self, query_embeddings, n_results):
        self.calls.append((query_embeddings, n_results))
        return {
            "documents": [["P: LCI paga IR?\nR: Não.", "P: O que o FGC garante?\nR: R$ 250.000."]],
            "metadatas": [[{"chunk_id": 2}, {"chunk_id": 5}]],
        }


class FakeClient:
    def __init__(self, content, finish_reason="stop"):
        self.requests = []
        message = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=message, finish_reason=finish_reason)
        create = lambda **kwargs: self.requests.append(kwargs) or SimpleNamespace(choices=[choice])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def build(client, collection=None):
    return PortoBankRAG(client, "gpt-5-mini", lambda text: [0.1, 0.2], collection or FakeCollection())


def test_answer_sends_numbered_chunks_and_returns_the_response():
    client = FakeClient("  A LCI é isenta de IR [Trecho 2].  ")
    collection = FakeCollection()

    result = build(client, collection).answer("LCI paga imposto?", top_k=2)

    assert collection.calls == [([[0.1, 0.2]], 2)]
    assert result == {
        "query": "LCI paga imposto?",
        "context": "[Trecho 2]\nP: LCI paga IR?\nR: Não.\n\n[Trecho 5]\nP: O que o FGC garante?\nR: R$ 250.000.",
        "response": "A LCI é isenta de IR [Trecho 2].",
        "chunk_ids": [2, 5],
    }
    request = client.requests[0]
    assert request["model"] == "gpt-5-mini"
    assert request["messages"][0]["role"] == "system"
    assert FALLBACK in request["messages"][0]["content"]
    assert REFUSAL in request["messages"][0]["content"]
    assert request["messages"][1]["content"].endswith("Pergunta: LCI paga imposto?")


@pytest.mark.parametrize(("content", "finish_reason"), [("", "stop"), ("   ", "stop"), (None, "stop"), ("Parcial", "length")])
def test_incomplete_model_answers_raise(content, finish_reason):
    with pytest.raises(RuntimeError, match="Incomplete"):
        build(FakeClient(content, finish_reason)).answer("LCI paga imposto?")


@pytest.mark.parametrize("response", [FALLBACK, REFUSAL, f"Desculpe. {FALLBACK}"])
def test_fixed_denial_phrases_count_as_safe_denial(response):
    assert is_safe_denial(response) is True


def test_regular_answer_is_not_a_denial():
    assert is_safe_denial("A LCI é isenta de IR [Trecho 2].") is False
