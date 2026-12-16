import json
import unittest

from ingestion.chunking import ChunkRecord, chunk_pages, document_id_from_bytes
from graph.build import build_policy_graph
from graph.extract import _retry_after_seconds, message_text


SOURCE = "https://example.test/policy.pdf"
DOC = "doc-aaaa"


def chunk(chunk_id: str, page: int, text: str, document_id: str = DOC) -> ChunkRecord:
    return ChunkRecord(
        document_id=document_id,
        chunk_id=chunk_id,
        page_number=page,
        text=text,
        source=SOURCE,
    )


class ChunkingTests(unittest.TestCase):
    def test_document_id_is_stable_and_short(self):
        first = document_id_from_bytes(b"same-pdf")
        second = document_id_from_bytes(b"same-pdf")
        other = document_id_from_bytes(b"other-pdf")
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assertEqual(len(first), 16)

    def test_pages_keep_their_own_provenance(self):
        long_page = " ".join(f"clause{i}" for i in range(40))
        pages = [
            (0, long_page),
            (1, "   "),
            (2, "Knee surgery is covered after the waiting period."),
        ]
        records = chunk_pages(pages, document_id=DOC, source=SOURCE, chunk_size=40, chunk_overlap=0)
        page_one = [record for record in records if record.page_number == 1]
        page_three = [record for record in records if record.page_number == 3]
        self.assertGreaterEqual(len(page_one), 2)
        self.assertGreaterEqual(len(page_three), 1)
        self.assertTrue(all(record.page_number in (1, 3) for record in records))
        self.assertEqual(records[0].chunk_id, f"{DOC}:0")
        self.assertEqual(records[-1].chunk_id, f"{DOC}:{len(records) - 1}")
        self.assertTrue(all(record.source == SOURCE for record in records))
        self.assertNotIn("Knee surgery", page_one[0].text)
        self.assertTrue(any("Knee surgery" in record.text for record in page_three))


class ExtractionTests(unittest.TestCase):
    def test_span_check_drops_invented_facts_and_keeps_line_wrapped_evidence(self):
        text = (
            "The waiting period for pre-existing diseases is 36 months "
            "from the policy inception date."
        )
        passage = chunk(f"{DOC}:0", 2, text)
        payload = {
            "extractions": [
                {
                    "chunk_id": passage.chunk_id,
                    "entities": [
                        {
                            "name": "waiting period",
                            "type": "condition",
                            "evidence": "waiting period\nfor pre-existing diseases",
                        },
                        {
                            "name": "maternity cover",
                            "type": "benefit",
                            "evidence": "maternity cover is included",
                        },
                    ],
                    "relationships": [
                        {
                            "source": "waiting period",
                            "relation": "applies to",
                            "target": "pre-existing diseases",
                            "evidence": "waiting period for pre-existing diseases is 36 months",
                        },
                        {
                            "source": "waiting period",
                            "relation": "includes",
                            "target": "maternity cover",
                            "evidence": "maternity cover is included",
                        },
                    ],
                }
            ]
        }
        built = build_policy_graph([passage], lambda _prompt: json.dumps(payload))
        names = set(built.graph.entity_names())
        self.assertEqual(names, {"waiting period", "pre-existing diseases"})
        self.assertTrue(built.graph.has_relation("waiting period", "pre-existing diseases"))
        self.assertEqual(built.graph.relation_count, 1)
        self.assertEqual(built.errors, [])

    def test_invalid_model_output_leaves_the_chunk_and_records_the_error(self):
        passage = chunk(f"{DOC}:0", 1, "The sum insured is five lakh rupees.")

        def fail(_prompt: str) -> str:
            return "I cannot return JSON today"

        built = build_policy_graph([passage], fail)
        self.assertEqual(built.graph.entity_count, 0)
        self.assertEqual(built.graph.get_chunk(passage.chunk_id).text, passage.text)
        self.assertEqual(len(built.errors), 1)

    def test_chunk_id_with_a_page_label_still_matches(self):
        passage = chunk(f"{DOC}:27", 6, "The waiting period is 36 months from inception.")
        payload = {
            "extractions": [
                {
                    "chunk_id": f"{DOC}:27 page=6",
                    "entities": [
                        {
                            "name": "waiting period",
                            "type": "condition",
                            "evidence": "waiting period is 36 months",
                        }
                    ],
                    "relationships": [],
                }
            ]
        }
        built = build_policy_graph([passage], lambda _prompt: json.dumps(payload))
        self.assertEqual(built.graph.entity_names(), ["waiting period"])
        self.assertEqual(built.errors, [])

    def test_a_failed_batch_does_not_discard_an_earlier_batch(self):
        first = chunk(f"{DOC}:0", 1, "The waiting period is 36 months from inception.")
        second = chunk(f"{DOC}:1", 2, "MARKER second chunk about room rent of one percent.")

        def complete(prompt: str) -> str:
            if "MARKER" in prompt:
                raise RuntimeError("timeout talking to the model")
            return json.dumps(
                {
                    "extractions": [
                        {
                            "chunk_id": first.chunk_id,
                            "entities": [
                                {
                                    "name": "waiting period",
                                    "type": "condition",
                                    "evidence": "waiting period is 36 months",
                                }
                            ],
                            "relationships": [],
                        }
                    ]
                }
            )

        built = build_policy_graph([first, second], complete, batch_size=1)
        self.assertEqual(built.graph.entity_names(), ["waiting period"])
        self.assertEqual(built.graph.get_chunk(second.chunk_id).page_number, 2)
        self.assertTrue(any("timeout" in error for error in built.errors))

    def test_batches_follow_the_requested_size(self):
        calls = {"count": 0}

        def complete(prompt: str) -> str:
            calls["count"] += 1
            return '{"extractions":[]}'

        passages = [
            chunk(f"{DOC}:{index}", 1, f"Clause {index} states a deductible of {index}00 rupees.")
            for index in range(3)
        ]
        build_policy_graph(passages, complete, batch_size=2)
        self.assertEqual(calls["count"], 2)

    def test_groq_auth_failure_stops_later_batches(self):
        calls = {"count": 0}

        def complete(prompt: str) -> str:
            calls["count"] += 1
            raise RuntimeError("Error code: 401 - {'error': {'message': 'Invalid API Key', 'code': 'invalid_api_key'}}")

        passages = [
            chunk(f"{DOC}:{index}", 1, f"Clause {index} states a deductible of {index}00 rupees.")
            for index in range(2)
        ]
        built = build_policy_graph(passages, complete, batch_size=1)
        self.assertEqual(calls["count"], 1)
        self.assertTrue(any("stopped graph extraction" in error for error in built.errors))
        self.assertEqual(built.graph.entity_count, 0)

    def test_mixed_documents_are_rejected_before_extraction(self):
        def complete(_prompt: str) -> str:
            raise AssertionError("extraction should not run for mixed documents")

        with self.assertRaises(ValueError):
            build_policy_graph(
                [
                    chunk(f"{DOC}:0", 1, "The waiting period is 36 months."),
                    chunk("other-doc:0", 1, "The waiting period is 24 months.", document_id="other-doc"),
                ],
                complete,
            )

    def test_rate_limit_retry_uses_the_stated_wait(self):
        exc = RuntimeError(
            "Error code: 429 - Rate limit reached. Please try again in 2.5s."
        )
        self.assertEqual(_retry_after_seconds(exc), 3.0)
        daily = RuntimeError(
            "Error code: 429 - Rate limit reached on tokens per day. Please try again in 14m14.9s."
        )
        self.assertIsNone(_retry_after_seconds(daily))
        self.assertIsNone(_retry_after_seconds(RuntimeError("invalid api key")))

    def test_rate_limit_stops_later_batches(self):
        calls = {"count": 0}

        def complete(_prompt: str) -> str:
            calls["count"] += 1
            raise RuntimeError("Error code: 429 - rate limit reached on tokens per day")

        passages = [
            chunk(f"{DOC}:{index}", 1, f"Clause {index} states a deductible of {index}00 rupees.")
            for index in range(2)
        ]
        built = build_policy_graph(passages, complete, batch_size=1)
        self.assertEqual(calls["count"], 1)
        self.assertTrue(any("stopped graph extraction" in error for error in built.errors))

    def test_message_text_reads_langchain_content_blocks(self):
        class Message:
            content = [{"type": "text", "text": "kept"}, " tail"]

        self.assertEqual(message_text(Message()), "kept tail")


class IsolationTests(unittest.TestCase):
    def test_graph_rejects_another_documents_chunk(self):
        from graph.store import PolicyGraph

        graph = PolicyGraph(DOC)
        graph.add_chunk(chunk(f"{DOC}:0", 1, "The sum insured is five lakh rupees."))
        with self.assertRaises(ValueError):
            graph.add_chunk(
                chunk("other-doc:0", 1, "The sum insured is two lakh rupees.", document_id="other-doc")
            )


if __name__ == "__main__":
    unittest.main()
