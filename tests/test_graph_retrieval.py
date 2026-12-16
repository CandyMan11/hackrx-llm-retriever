import unittest

from ingestion.chunking import ChunkRecord
from graph.models import AcceptedEntity, AcceptedRelation
from graph.retrieve import question_needs_graph, retrieve_related_chunks, suggest_retrieval_mode
from graph.store import PolicyGraph


DOC = "policy-a"
SOURCE = "https://example.test/policy.pdf"


def chunk(chunk_id: str, page: int, text: str) -> ChunkRecord:
    return ChunkRecord(
        document_id=DOC,
        chunk_id=chunk_id,
        page_number=page,
        text=text,
        source=SOURCE,
    )


def entity(name: str, normalized: str, evidence: str, chunk_id: str, page: int) -> AcceptedEntity:
    return AcceptedEntity(
        name=name,
        normalized=normalized,
        type="condition",
        evidence=evidence,
        chunk_id=chunk_id,
        page_number=page,
        document_id=DOC,
    )


def collapse_key(text: str) -> str:
    return " ".join(text.split()).casefold()


def relation_phrase(source, target, wording, evidence, chunk_id, page):
    from graph.models import AcceptedRelation

    return AcceptedRelation(
        source=source,
        source_normalized=source,
        relation=wording,
        target=target,
        target_normalized=target,
        evidence=evidence,
        chunk_id=chunk_id,
        page_number=page,
        document_id=DOC,
    )


def relation(
    source: str,
    source_norm: str,
    target: str,
    target_norm: str,
    evidence: str,
    chunk_id: str,
    page: int,
) -> AcceptedRelation:
    return AcceptedRelation(
        source=source,
        source_normalized=source_norm,
        relation="applies to",
        target=target,
        target_normalized=target_norm,
        evidence=evidence,
        chunk_id=chunk_id,
        page_number=page,
        document_id=DOC,
    )


def sample_graph() -> PolicyGraph:
    waiting = chunk(
        f"{DOC}:0",
        1,
        "The waiting period for pre-existing diseases is 36 months from the policy inception date.",
    )
    linked = chunk(
        f"{DOC}:1",
        4,
        "Pre-existing diseases remain excluded until the stated waiting condition is complete.",
    )
    grace = chunk(
        f"{DOC}:2",
        5,
        "The grace period is 15 days after the due date.",
    )
    graph = PolicyGraph(DOC)
    for passage in (waiting, linked, grace):
        graph.add_chunk(passage)
    graph.add_entity(entity("waiting period", "waiting period", "waiting period for pre-existing diseases", waiting.chunk_id, 1))
    graph.add_entity(entity("pre-existing diseases", "pre-existing diseases", "pre-existing diseases", waiting.chunk_id, 1))
    graph.add_entity(entity("pre-existing diseases", "pre-existing diseases", "Pre-existing diseases", linked.chunk_id, 4))
    graph.add_entity(entity("grace period", "grace period", "grace period", grace.chunk_id, 5))
    graph.add_entity(entity("period", "period", "grace period", grace.chunk_id, 5))
    graph.add_relation(
        relation(
            "waiting period",
            "waiting period",
            "pre-existing diseases",
            "pre-existing diseases",
            "waiting period for pre-existing diseases is 36 months",
            waiting.chunk_id,
            1,
        )
    )
    return graph


class RetrievalTests(unittest.TestCase):
    def test_one_hop_returns_a_connected_chunk_the_question_does_not_name(self):
        graph = sample_graph()
        hits = retrieve_related_chunks(graph, "What is the waiting period?")
        by_id = {hit.chunk_id: hit for hit in hits}

        self.assertEqual(set(by_id), {f"{DOC}:0", f"{DOC}:1"})
        self.assertEqual(by_id[f"{DOC}:0"].hop, 0)
        self.assertEqual(by_id[f"{DOC}:1"].hop, 1)
        self.assertEqual(by_id[f"{DOC}:1"].page_number, 4)
        self.assertEqual(by_id[f"{DOC}:1"].document_id, DOC)
        self.assertEqual(by_id[f"{DOC}:1"].matched_entities, ("waiting period",))
        self.assertIn(
            "waiting period -> applies to -> pre-existing diseases",
            by_id[f"{DOC}:1"].relations,
        )
        self.assertEqual([hit.chunk_id for hit in hits], [f"{DOC}:0", f"{DOC}:1"])

    def test_zero_hops_stay_on_the_matched_chunk(self):
        hits = retrieve_related_chunks(sample_graph(), "What is the waiting period?", hops=0)
        self.assertEqual([hit.chunk_id for hit in hits], [f"{DOC}:0"])

    def test_shorter_entity_inside_a_longer_name_is_not_a_separate_seed(self):
        graph = sample_graph()
        matches = graph.match_entities("What is the waiting period?")
        self.assertEqual([match.name for match in matches], ["waiting period"])
        hits = retrieve_related_chunks(graph, "What is the waiting period?")
        self.assertNotIn(f"{DOC}:2", {hit.chunk_id for hit in hits})

    def test_question_with_no_entity_returns_nothing(self):
        hits = retrieve_related_chunks(sample_graph(), "What is the room rent limit?")
        self.assertEqual(hits, [])

    def test_both_named_entities_are_direct_hits(self):
        hits = retrieve_related_chunks(
            sample_graph(),
            "How does the waiting period relate to pre-existing diseases?",
        )
        self.assertEqual({hit.chunk_id for hit in hits}, {f"{DOC}:0", f"{DOC}:1"})
        self.assertTrue(all(hit.hop == 0 for hit in hits))

    def test_invented_entity_cannot_be_inserted(self):
        graph = sample_graph()
        added = graph.add_entity(
            entity(
                "maternity cover",
                "maternity cover",
                "maternity cover is included",
                f"{DOC}:0",
                1,
            )
        )
        self.assertFalse(added)
        self.assertNotIn("maternity cover", graph.entity_names())


class RoutingTests(unittest.TestCase):
    def test_definitional_question_stays_on_vector_retrieval(self):
        self.assertEqual(
            suggest_retrieval_mode(sample_graph(), "What is the waiting period?"),
            "vector",
        )
        self.assertFalse(question_needs_graph("What is the waiting period for pre-existing diseases?"))

    def test_relational_wording_asks_for_the_graph_before_extraction(self):
        self.assertTrue(question_needs_graph("What is excluded for the waiting period?"))

    def test_two_entities_select_hybrid_retrieval(self):
        self.assertEqual(
            suggest_retrieval_mode(
                sample_graph(),
                "How does the waiting period relate to pre-existing diseases?",
            ),
            "hybrid",
        )

    def test_exclusion_wording_selects_hybrid_for_one_entity(self):
        self.assertEqual(
            suggest_retrieval_mode(sample_graph(), "What is excluded for the waiting period?"),
            "hybrid",
        )

    def test_unknown_question_stays_on_vector_retrieval(self):
        self.assertEqual(
            suggest_retrieval_mode(sample_graph(), "What is the room rent limit?"),
            "vector",
        )

    def test_longer_if_both_apply_is_hybrid_without_the_old_cue_list(self):
        question = "Which waiting period is longer if both apply to a specified disease?"
        self.assertTrue(question_needs_graph(question))
        graph = sample_graph()
        self.assertEqual(suggest_retrieval_mode(graph, question), "hybrid")
        texts = " ".join(hit.text for hit in retrieve_related_chunks(graph, question))
        self.assertIn("36 months", texts)
        self.assertIn("excluded until", texts)


class ConceptMatchTests(unittest.TestCase):
    def test_parenthetical_abbreviation_matches_the_concept(self):
        passage = chunk(
            f"{DOC}:0",
            2,
            "Expenses for a pre-existing disease (PED) are excluded until 36 months.",
        )
        graph = PolicyGraph(DOC)
        graph.add_chunk(passage)
        graph.add_entity(
            entity(
                "pre-existing disease",
                "pre-existing disease",
                "pre-existing disease (PED)",
                passage.chunk_id,
                2,
            )
        )
        matches = graph.match_entities("What does PED mean for this policy?")
        self.assertEqual([match.name for match in matches], ["pre-existing disease"])
        hits = retrieve_related_chunks(graph, "What does PED mean for this policy?")
        self.assertIn("PED = pre-existing disease", hits[0].relations)
        self.assertNotIn("same_as", " ".join(hits[0].relations))

    def test_surface_variant_matches_without_a_synonym_list(self):
        passage = chunk(
            f"{DOC}:0",
            1,
            "A pre-existing disease is excluded until the waiting period ends.",
        )
        graph = PolicyGraph(DOC)
        graph.add_chunk(passage)
        graph.add_entity(
            entity(
                "pre-existing disease",
                "pre-existing disease",
                "pre-existing disease",
                passage.chunk_id,
                1,
            )
        )
        matches = graph.match_entities("What applies to pre existing diseases?")
        self.assertEqual([match.name for match in matches], ["pre-existing disease"])

    def test_two_wordings_share_a_predicate_and_keep_both_sentences(self):
        passage = chunk(
            f"{DOC}:0",
            3,
            "Specified diseases are excluded until 36 months. They are not covered until 36 months.",
        )
        graph = PolicyGraph(DOC)
        graph.add_chunk(passage)
        graph.add_entity(entity("specified diseases", "specified diseases", "Specified diseases", passage.chunk_id, 3))
        graph.add_entity(entity("cover", "cover", "not covered until 36 months", passage.chunk_id, 3))
        self.assertTrue(
            graph.add_relation(
                relation_phrase(
                    "specified diseases",
                    "cover",
                    "excluded until",
                    "excluded until 36 months",
                    passage.chunk_id,
                    3,
                )
            )
        )
        self.assertTrue(
            graph.add_relation(
                relation_phrase(
                    "specified diseases",
                    "cover",
                    "not covered until",
                    "not covered until 36 months",
                    passage.chunk_id,
                    3,
                )
            )
        )
        edges = graph.policy_edges("specified diseases", "cover")
        self.assertEqual({edge["predicate"] for edge in edges}, {"excluded_until"})
        self.assertEqual(
            {edge["evidence"] for edge in edges},
            {"excluded until 36 months", "not covered until 36 months"},
        )
        self.assertEqual({edge["relation"] for edge in edges}, {"excluded until", "not covered until"})

    def test_room_rent_does_not_match_waiting_period(self):
        graph = sample_graph()
        embedded: list[list[str]] = []

        def embed(texts: list[str]) -> list[list[float]]:
            embedded.append(list(texts))
            vectors = {
                "waiting period": [1.0, 0.0, 0.0],
                "grace period": [0.55, 0.84, 0.0],
                "what is the room rent limit?": [0.0, 0.05, 0.99],
                "how long is the grace period?": [0.50, 0.86, 0.0],
            }
            return [vectors.get(collapse_key(text), [0.0, 0.0, 1.0]) for text in texts]

        graph.cache_concept_embeddings(embed)
        concept_calls = len(embedded)
        room = graph.match_entities("What is the room rent limit?")
        grace = graph.match_entities("How long is the grace period?")
        self.assertEqual(len(embedded), concept_calls + 2)
        self.assertNotIn("waiting period", [match.name for match in room])
        self.assertEqual([match.name for match in grace], ["grace period"])
        self.assertEqual(concept_calls, 1)

    def test_alias_with_no_support_in_the_chunk_is_dropped(self):
        passage = chunk(f"{DOC}:0", 1, "Joint replacement is excluded until 24 months.")
        graph = PolicyGraph(DOC)
        graph.add_chunk(passage)
        graph.add_entity(
            entity(
                "joint replacement",
                "joint replacement",
                "Joint replacement",
                passage.chunk_id,
                1,
            )
        )
        self.assertFalse(graph.add_alias("joint replacement", "knee surgery"))
        self.assertEqual(graph.match_entities("Is knee surgery covered?"), [])


if __name__ == "__main__":
    unittest.main()
