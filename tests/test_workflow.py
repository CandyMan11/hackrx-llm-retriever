import unittest

from ingestion.chunking import ChunkRecord
from graph.models import AcceptedEntity, AcceptedRelation
from graph.store import PolicyGraph
from workflows.policy_qa import PolicyDeps, answer_questions, compile_policy_workflow, load_policy_graph
from workflows.state import ABSTAIN_ANSWER, Passage


DOC = "policy-a"
SOURCE = "https://example.test/policy.pdf"
WAITING = "The waiting period for pre-existing diseases is 36 months from the policy inception date."
LINKED = "Pre-existing diseases remain excluded until the stated waiting condition is complete."
ROOM = "Room rent is limited to one percent of the sum insured."


def chunk(chunk_id: str, page: int, text: str, document_id: str = DOC) -> ChunkRecord:
    return ChunkRecord(
        document_id=document_id,
        chunk_id=chunk_id,
        page_number=page,
        text=text,
        source=SOURCE,
    )


def passage(chunk_id: str, page: int, text: str) -> Passage:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "page_number": page,
        "source": SOURCE,
        "origin": "vector",
        "has_relation": False,
    }


def policy_graph() -> PolicyGraph:
    waiting = chunk(f"{DOC}:0", 1, WAITING)
    linked = chunk(f"{DOC}:1", 4, LINKED)
    graph = PolicyGraph(DOC)
    graph.add_chunk(waiting)
    graph.add_chunk(linked)
    graph.add_entity(
        AcceptedEntity("waiting period", "waiting period", "condition", "waiting period for pre-existing diseases", waiting.chunk_id, 1, DOC)
    )
    graph.add_entity(
        AcceptedEntity("pre-existing diseases", "pre-existing diseases", "condition", "pre-existing diseases", waiting.chunk_id, 1, DOC)
    )
    graph.add_entity(
        AcceptedEntity("pre-existing diseases", "pre-existing diseases", "condition", "Pre-existing diseases", linked.chunk_id, 4, DOC)
    )
    graph.add_relation(
        AcceptedRelation(
            "waiting period",
            "waiting period",
            "applies to",
            "pre-existing diseases",
            "pre-existing diseases",
            "waiting period for pre-existing diseases is 36 months",
            waiting.chunk_id,
            1,
            DOC,
        )
    )
    return graph


def vector_with_duplicate(question: str) -> list[Passage]:
    return [
        passage(f"{DOC}:0", 1, WAITING),
        passage(f"{DOC}:9", 9, ROOM),
    ]


class RoutingTests(unittest.TestCase):
    def test_definitional_question_stays_on_vector_passages(self):
        workflow = compile_policy_workflow(
            PolicyDeps(
                graph=policy_graph(),
                vector_search=vector_with_duplicate,
                answer_question=lambda question, context: "The waiting period is 36 months.",
            )
        )
        result = workflow.invoke({"question": "What is the waiting period?"})
        self.assertEqual(result["retrieval_mode"], "vector")
        self.assertEqual(result["graph_passages"], [])
        self.assertIn(WAITING, result["merged_context"])
        self.assertNotIn(LINKED, result["merged_context"])
        self.assertEqual(result["answer"], "The waiting period is 36 months.")

    def test_relational_question_uses_hybrid_retrieval(self):
        workflow = compile_policy_workflow(
            PolicyDeps(
                graph=policy_graph(),
                vector_search=vector_with_duplicate,
                answer_question=lambda question, context: "The waiting period applies to pre-existing diseases.",
            )
        )
        result = workflow.invoke(
            {"question": "How does the waiting period relate to pre-existing diseases?"}
        )
        self.assertEqual(result["retrieval_mode"], "hybrid")
        self.assertTrue(result["graph_passages"])


class AggregateTests(unittest.TestCase):
    def test_hybrid_context_keeps_the_linked_page_and_drops_the_duplicate(self):
        workflow = compile_policy_workflow(
            PolicyDeps(
                graph=policy_graph(),
                vector_search=vector_with_duplicate,
                answer_question=lambda question, context: "The waiting period applies to pre-existing diseases.",
            )
        )
        result = workflow.invoke(
            {"question": "How does the waiting period relate to pre-existing diseases?"}
        )
        context = result["merged_context"]
        self.assertEqual(context.count(WAITING), 1)
        self.assertIn(LINKED, context)
        self.assertLess(context.index(LINKED), context.index(ROOM))
        self.assertIn("page 4", context)
        self.assertIn(SOURCE, context)
        self.assertIn(f"{DOC}:1", context)


class ValidationTests(unittest.TestCase):
    def test_empty_context_abstains_without_calling_the_model(self):
        def answer_question(question: str, context: str) -> str:
            raise AssertionError("the model should not guess without passages")

        workflow = compile_policy_workflow(
            PolicyDeps(
                graph=policy_graph(),
                vector_search=lambda question: [],
                answer_question=answer_question,
            )
        )
        result = workflow.invoke({"question": "What is the room rent limit?"})
        self.assertEqual(result["validation_result"], "insufficient")
        self.assertEqual(result["answer"], ABSTAIN_ANSWER)

    def test_unsupported_answer_is_replaced_with_the_abstain_sentence(self):
        workflow = compile_policy_workflow(
            PolicyDeps(
                graph=policy_graph(),
                vector_search=lambda question: [passage(f"{DOC}:0", 1, WAITING)],
                answer_question=lambda question, context: (
                    "Maternity cover begins after nine months of continuous coverage."
                ),
            )
        )
        result = workflow.invoke({"question": "What is the waiting period?"})
        self.assertEqual(result["answer"], ABSTAIN_ANSWER)
        self.assertEqual(result["validation_result"], "insufficient")


class GraphFailureTests(unittest.TestCase):
    def test_failed_extraction_still_returns_the_vector_answer(self):
        calls = {"n": 0}

        def complete(prompt: str) -> str:
            calls["n"] += 1
            raise RuntimeError("groq down")

        graph, errors = load_policy_graph([chunk(f"{DOC}:0", 1, WAITING)], complete)
        self.assertIsNotNone(graph)
        self.assertEqual(graph.entity_count, 0)
        self.assertTrue(errors)

        def vector_search(question: str) -> list[Passage]:
            return [passage(f"{DOC}:0", 1, WAITING)]

        answers = answer_questions(
            [
                "What is the waiting period?",
                "How does the waiting period relate to pre-existing diseases?",
            ],
            PolicyDeps(
                graph=graph,
                vector_search=vector_search,
                answer_question=lambda question, context: "The waiting period is 36 months.",
            ),
        )
        self.assertEqual(
            answers,
            ["The waiting period is 36 months.", "The waiting period is 36 months."],
        )
        self.assertEqual(calls["n"], 1)

    def test_failed_graph_build_still_returns_the_vector_answer(self):
        def complete(prompt: str) -> str:
            raise AssertionError("mixed documents are rejected before extraction")

        graph, errors = load_policy_graph(
            [
                chunk(f"{DOC}:0", 1, WAITING),
                chunk("other-doc:0", 1, "The sum insured is two lakh rupees.", document_id="other-doc"),
            ],
            complete,
        )
        self.assertIsNone(graph)
        self.assertTrue(any("graph build failed" in error for error in errors))
        answers = answer_questions(
            ["What is the waiting period?"],
            PolicyDeps(
                graph=None,
                vector_search=lambda question: [passage(f"{DOC}:0", 1, WAITING)],
                answer_question=lambda question, context: "The waiting period is 36 months.",
            ),
        )
        self.assertEqual(answers, ["The waiting period is 36 months."])


if __name__ == "__main__":
    unittest.main()
