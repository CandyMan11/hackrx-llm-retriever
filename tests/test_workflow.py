import unittest

from ingestion.chunking import ChunkRecord
from graph.models import AcceptedEntity, AcceptedRelation
from graph.store import PolicyGraph
from graph.build import build_policy_graph
from graph.retrieve import retrieve_related_chunks
from workflows.document_cache import CachedDocument, reset_document_cache_for_tests
from graph.retrieve import question_needs_graph
from workflows.policy_qa import PolicyDeps, answer_questions, compile_policy_workflow, load_policy_graph
from workflows.policy_session import ensure_graph_for_questions
from workflows.state import ABSTAIN_ANSWER, Passage


DOC = "policy-a"
SOURCE = "https://example.test/policy.pdf"
WAITING = "The waiting period for pre-existing diseases is 36 months from the policy inception date."
LINKED = "Pre-existing diseases remain excluded until the stated waiting condition is complete."
ROOM = "Room rent is limited to one percent of the sum insured."
EXCLUSION = (
    "The standard exclusion for pre-existing diseases lasts 48 months after renewal."
)


def chunk(chunk_id: str, page: int, text: str, document_id: str = DOC) -> ChunkRecord:
    return ChunkRecord(
        document_id=document_id,
        chunk_id=chunk_id,
        page_number=page,
        text=text,
        source=SOURCE,
    )


def passage(chunk_id: str, page: int, text: str, *, hop: int = 99) -> Passage:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "page_number": page,
        "source": SOURCE,
        "origin": "vector",
        "has_relation": False,
        "relations": (),
        "hop": hop,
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


def two_hop_policy_graph() -> PolicyGraph:
    waiting = chunk(f"{DOC}:0", 1, WAITING)
    bridge = chunk(
        f"{DOC}:1",
        4,
        "Pre-existing diseases remain excluded until the standard exclusion applies.",
    )
    distant = chunk(f"{DOC}:12", 12, EXCLUSION)
    graph = PolicyGraph(DOC)
    for record in (waiting, bridge, distant):
        graph.add_chunk(record)
    graph.add_entity(
        AcceptedEntity(
            "waiting period",
            "waiting period",
            "condition",
            "waiting period for pre-existing diseases",
            waiting.chunk_id,
            1,
            DOC,
        )
    )
    graph.add_entity(
        AcceptedEntity(
            "pre-existing diseases",
            "pre-existing diseases",
            "condition",
            "pre-existing diseases",
            waiting.chunk_id,
            1,
            DOC,
        )
    )
    graph.add_entity(
        AcceptedEntity(
            "pre-existing diseases",
            "pre-existing diseases",
            "condition",
            "Pre-existing diseases",
            bridge.chunk_id,
            4,
            DOC,
        )
    )
    graph.add_entity(
        AcceptedEntity(
            "standard exclusion",
            "standard exclusion",
            "condition",
            "standard exclusion",
            bridge.chunk_id,
            4,
            DOC,
        )
    )
    graph.add_entity(
        AcceptedEntity(
            "standard exclusion",
            "standard exclusion",
            "condition",
            "standard exclusion for pre-existing diseases",
            distant.chunk_id,
            12,
            DOC,
        )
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
    graph.add_relation(
        AcceptedRelation(
            "pre-existing diseases",
            "pre-existing diseases",
            "links to",
            "standard exclusion",
            "standard exclusion",
            "standard exclusion applies",
            bridge.chunk_id,
            4,
            DOC,
        )
    )
    graph.add_relation(
        AcceptedRelation(
            "standard exclusion",
            "standard exclusion",
            "defines",
            "pre-existing diseases",
            "pre-existing diseases",
            "standard exclusion for pre-existing diseases lasts 48 months",
            distant.chunk_id,
            12,
            DOC,
        )
    )
    return graph


class FakeVectorStore:
    def as_retriever(self, search_kwargs=None):
        return self

    def invoke(self, question: str):
        return []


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

    def test_longer_if_both_apply_keeps_both_evidence_passages(self):
        question = "Which waiting period is longer if both apply to a specified disease?"
        self.assertTrue(question_needs_graph(question))
        workflow = compile_policy_workflow(
            PolicyDeps(
                graph=policy_graph(),
                vector_search=vector_with_duplicate,
                answer_question=lambda question, context: (
                    "The longer waiting period applies, which is 36 months."
                ),
            )
        )
        result = workflow.invoke({"question": question})
        self.assertEqual(result["retrieval_mode"], "hybrid")
        self.assertIn(WAITING, result["merged_context"])
        self.assertIn(LINKED, result["merged_context"])
        self.assertNotIn("same_as", result["merged_context"])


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
        self.assertTrue(
            context.startswith(
                "RELATIONS:\nwaiting period -> applies to -> pre-existing diseases"
            )
        )
        self.assertEqual(
            context.count("waiting period -> applies to -> pre-existing diseases"),
            1,
        )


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

    def test_grounded_comparison_is_kept(self):
        workflow = compile_policy_workflow(
            PolicyDeps(
                graph=policy_graph(),
                vector_search=vector_with_duplicate,
                answer_question=lambda question, context: (
                    "The longer waiting period applies, which is 36 months."
                ),
            )
        )
        result = workflow.invoke(
            {"question": "How does the waiting period relate to pre-existing diseases?"}
        )
        self.assertIn(WAITING, result["merged_context"])
        self.assertIn(LINKED, result["merged_context"])
        self.assertEqual(
            result["answer"],
            "The longer waiting period applies, which is 36 months.",
        )

    def test_invented_duration_is_replaced_with_the_abstain_sentence(self):
        workflow = compile_policy_workflow(
            PolicyDeps(
                graph=policy_graph(),
                vector_search=vector_with_duplicate,
                answer_question=lambda question, context: (
                    "The longer waiting period applies, which is 48 months."
                ),
            )
        )
        result = workflow.invoke(
            {"question": "How does the waiting period relate to pre-existing diseases?"}
        )
        self.assertIn(WAITING, result["merged_context"])
        self.assertIn(LINKED, result["merged_context"])
        self.assertEqual(result["answer"], ABSTAIN_ANSWER)
        self.assertEqual(result["validation_result"], "insufficient")


class CacheTests(unittest.TestCase):
    def setUp(self):
        reset_document_cache_for_tests()

    def test_plain_question_does_not_run_the_extractor(self):
        calls = {"n": 0}

        def complete(prompt: str) -> str:
            calls["n"] += 1
            return '{"extractions":[]}'

        entry = CachedDocument(
            document_id=DOC,
            source=SOURCE,
            records=[chunk(f"{DOC}:0", 1, WAITING)],
            vectorstore=FakeVectorStore(),
        )
        ensure_graph_for_questions(entry, ["What is the waiting period?"], complete)
        self.assertEqual(calls["n"], 0)
        self.assertFalse(entry.extraction_attempted)

    def test_second_request_reuses_graph_without_calling_the_extractor(self):
        calls = {"n": 0}

        def complete(prompt: str) -> str:
            calls["n"] += 1
            return '{"extractions":[]}'

        entry = CachedDocument(
            document_id=DOC,
            source=SOURCE,
            records=[chunk(f"{DOC}:0", 1, WAITING)],
            vectorstore=FakeVectorStore(),
        )
        ensure_graph_for_questions(
            entry,
            ["What is excluded for the waiting period?"],
            complete,
        )
        first = calls["n"]
        self.assertGreater(first, 0)
        ensure_graph_for_questions(
            entry,
            ["How does the waiting period relate to pre-existing diseases?"],
            complete,
        )
        self.assertEqual(calls["n"], first)

    def test_two_relational_questions_in_one_request_build_once(self):
        calls = {"n": 0}

        def complete(prompt: str) -> str:
            calls["n"] += 1
            return '{"extractions":[]}'

        records = [chunk(f"{DOC}:0", 1, WAITING), chunk(f"{DOC}:1", 4, LINKED)]
        entry = CachedDocument(
            document_id=DOC,
            source=SOURCE,
            records=records,
            vectorstore=FakeVectorStore(),
        )
        ensure_graph_for_questions(
            entry,
            [
                "How does the waiting period relate to pre-existing diseases?",
                "What is excluded for the waiting period?",
            ],
            complete,
        )
        built_calls = calls["n"]
        self.assertEqual(built_calls, 1)
        self.assertTrue(entry.extraction_attempted)
        self.assertIsNotNone(entry.graph)

    def test_rate_limited_extraction_still_answers_and_skips_later_extraction(self):
        batch = {"n": 0}

        def complete(prompt: str) -> str:
            batch["n"] += 1
            if batch["n"] > 1:
                raise RuntimeError("rate_limit exceeded")
            payload = {
                "extractions": [
                    {
                        "chunk_id": f"{DOC}:0",
                        "entities": [
                            {
                                "name": "waiting period",
                                "type": "condition",
                                "evidence": "waiting period for pre-existing diseases",
                            }
                        ],
                        "relationships": [],
                    }
                ]
            }
            import json

            return json.dumps(payload)

        records = [chunk(f"{DOC}:0", 1, WAITING), chunk(f"{DOC}:1", 4, LINKED)]
        built = build_policy_graph(records, complete, batch_size=1, concurrency=1)
        self.assertTrue(built.errors)
        self.assertIsNotNone(built.graph)
        graph = built.graph
        entry = CachedDocument(
            document_id=DOC,
            source=SOURCE,
            records=records,
            vectorstore=FakeVectorStore(),
            graph=graph,
            extraction_attempted=True,
        )
        ensure_graph_for_questions(
            entry,
            ["How does the waiting period relate to pre-existing diseases?"],
            complete,
        )
        self.assertEqual(batch["n"], 2)
        answers = answer_questions(
            ["What is the waiting period?"],
            PolicyDeps(
                graph=entry.graph,
                vector_search=lambda question: [passage(f"{DOC}:0", 1, WAITING)],
                answer_question=lambda question, context: "The waiting period is 36 months.",
            ),
        )
        self.assertEqual(answers, ["The waiting period is 36 months."])


class TwoHopTests(unittest.TestCase):
    def test_hybrid_question_reaches_a_chunk_two_hops_away(self):
        graph = two_hop_policy_graph()
        vector_only = [
            passage(f"{DOC}:0", 1, WAITING),
            passage(f"{DOC}:9", 9, ROOM),
        ]
        workflow = compile_policy_workflow(
            PolicyDeps(
                graph=graph,
                vector_search=lambda question: vector_only,
                answer_question=lambda question, context: "The standard exclusion lasts 48 months.",
            )
        )
        result = workflow.invoke(
            {
                "question": (
                    "What is the difference between the waiting period and "
                    "the standard exclusion?"
                )
            }
        )
        self.assertEqual(result["retrieval_mode"], "hybrid")
        self.assertIn(EXCLUSION, result["merged_context"])
        self.assertNotIn(LINKED, result["merged_context"])

    def test_two_hop_retrieval_includes_distant_chunk(self):
        graph = two_hop_policy_graph()
        hits = retrieve_related_chunks(
            graph,
            "How does the waiting period relate to exclusions?",
            hops=2,
        )
        chunk_ids = {hit.chunk_id for hit in hits}
        self.assertIn(f"{DOC}:12", chunk_ids)
        distant = next(hit for hit in hits if hit.chunk_id == f"{DOC}:12")
        self.assertGreaterEqual(distant.hop, 1)
        self.assertLessEqual(distant.hop, 2)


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
