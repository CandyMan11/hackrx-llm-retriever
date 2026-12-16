from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from langgraph.graph import END, START, StateGraph

from graph.build import build_policy_graph
from graph.extract import CompleteFn
from graph.retrieve import RetrievedChunk, retrieve_related_chunks, suggest_retrieval_mode
from graph.store import PolicyGraph
from ingestion.chunking import ChunkRecord

from workflows.state import (
    ABSTAIN_ANSWER,
    Passage,
    QAState,
    answer_supported,
    is_abstain,
)

VectorSearch = Callable[[str], Sequence[Passage]]
AnswerQuestion = Callable[[str, str], str]


@dataclass
class PolicyDeps:
    """Per-document tools. The PolicyGraph is built once and reused for every question."""

    graph: PolicyGraph | None
    vector_search: VectorSearch
    answer_question: AnswerQuestion


def load_policy_graph(
    chunks: list[ChunkRecord],
    complete: CompleteFn,
    *,
    concurrency: int = 1,
) -> tuple[PolicyGraph | None, list[str]]:
    """Build one graph for the PDF. Extraction errors are recorded and do not raise."""
    try:
        built = build_policy_graph(chunks, complete, concurrency=concurrency)
    except Exception as exc:
        message = f"graph build failed: {exc}"
        print(message)
        return None, [message]
    if built.errors:
        print(
            f"Graph extraction recorded {len(built.errors)} error(s); "
            "answering with vector retrieval and any graph facts that were kept."
        )
        for error in built.errors:
            print(f"Graph extraction: {error}")
    return built.graph, list(built.errors)


def answer_questions(questions: list[str], deps: PolicyDeps) -> list[str]:
    workflow = compile_policy_workflow(deps)
    answers: list[str] = []
    for question in questions:
        result = workflow.invoke({"question": question})
        answers.append(result.get("answer") or ABSTAIN_ANSWER)
    return answers


def compile_policy_workflow(deps: PolicyDeps):
    def analyze(state: QAState) -> dict:
        if deps.graph is None:
            mode = "vector"
        else:
            mode = suggest_retrieval_mode(deps.graph, state["question"])
        return {
            "retrieval_mode": mode,
            "vector_passages": [],
            "graph_passages": [],
            "merged_context": "",
            "validation_result": "insufficient",
            "answer": "",
        }

    def retrieve_vector(state: QAState) -> dict:
        found = list(deps.vector_search(state["question"]))[:5]
        return {"vector_passages": [_vector_passage(item) for item in found]}

    def retrieve_graph(state: QAState) -> dict:
        if deps.graph is None or state.get("retrieval_mode") != "hybrid":
            return {"graph_passages": []}
        related = retrieve_related_chunks(deps.graph, state["question"], hops=2)
        return {"graph_passages": [_graph_passage(item) for item in related]}

    def aggregate(state: QAState) -> dict:
        merged = _merge_passages(
            list(state.get("graph_passages") or []),
            list(state.get("vector_passages") or []),
        )
        return {"merged_context": format_passages(merged)}

    def validate(state: QAState) -> dict:
        context = state.get("merged_context") or ""
        if context.strip():
            return {"validation_result": "sufficient"}
        return {"validation_result": "insufficient", "answer": ABSTAIN_ANSWER}

    def answer(state: QAState) -> dict:
        if state.get("validation_result") != "sufficient":
            return {"validation_result": "insufficient", "answer": ABSTAIN_ANSWER}
        generated = deps.answer_question(state["question"], state.get("merged_context") or "")
        text = (generated or "").strip()
        if is_abstain(text):
            return {"answer": ABSTAIN_ANSWER}
        if not answer_supported(text, state.get("merged_context") or ""):
            return {"validation_result": "insufficient", "answer": ABSTAIN_ANSWER}
        return {"answer": text}

    def route_after_vector(state: QAState) -> str:
        if state.get("retrieval_mode") == "hybrid":
            return "graph"
        return "aggregate"

    builder = StateGraph(QAState)
    builder.add_node("analyze", analyze)
    builder.add_node("vector", retrieve_vector)
    builder.add_node("graph", retrieve_graph)
    builder.add_node("aggregate", aggregate)
    builder.add_node("validate", validate)
    builder.add_node("answer", answer)
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", "vector")
    builder.add_conditional_edges(
        "vector",
        route_after_vector,
        {"graph": "graph", "aggregate": "aggregate"},
    )
    builder.add_edge("graph", "aggregate")
    builder.add_edge("aggregate", "validate")
    builder.add_edge("validate", "answer")
    builder.add_edge("answer", END)
    return builder.compile()


def format_passages(passages: Sequence[Passage]) -> str:
    graph_sorted = sorted(
        (passage for passage in passages if passage.get("origin") == "graph"),
        key=lambda passage: (passage.get("hop", 0), passage["page_number"], passage["chunk_id"]),
    )
    vector_sorted = sorted(
        (passage for passage in passages if passage.get("origin") != "graph"),
        key=lambda passage: (passage["page_number"], passage["chunk_id"]),
    )
    ordered = [*graph_sorted, *vector_sorted]
    relations: list[str] = []
    seen: set[str] = set()
    for passage in graph_sorted:
        for relation in passage.get("relations") or ():
            if relation in seen:
                continue
            seen.add(relation)
            relations.append(relation)
    blocks: list[str] = []
    if relations:
        blocks.append("RELATIONS:\n" + "\n".join(relations))
    for passage in ordered:
        header = (
            f"[page {passage['page_number']} | {passage['source']} | {passage['chunk_id']}]"
        )
        blocks.append(f"{header}\n{passage['text']}")
    return "\n\n".join(blocks)


def _merge_passages(graph_passages: list[Passage], vector_passages: list[Passage]) -> list[Passage]:
    ranked_graph = sorted(
        graph_passages,
        key=lambda passage: (passage.get("hop", 0), 0 if passage["has_relation"] else 1),
    )
    merged: list[Passage] = []
    seen: set[str] = set()
    for passage in [*ranked_graph, *vector_passages]:
        key = passage["chunk_id"] or passage["text"]
        if key in seen:
            continue
        seen.add(key)
        merged.append(passage)
    return merged


def _vector_passage(passage: Passage) -> Passage:
    return {
        "chunk_id": passage["chunk_id"],
        "text": passage["text"],
        "page_number": int(passage["page_number"]),
        "source": passage["source"],
        "origin": "vector",
        "has_relation": False,
        "relations": (),
        "hop": 99,
    }


def _graph_passage(chunk: RetrievedChunk) -> Passage:
    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "page_number": chunk.page_number,
        "source": chunk.source,
        "origin": "graph",
        "has_relation": bool(chunk.relations),
        "relations": tuple(chunk.relations),
        "hop": chunk.hop,
    }
