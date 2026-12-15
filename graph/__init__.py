"""Per-document knowledge graph used beside FAISS.

The live question path builds one graph per PDF and reuses it for every
question on that document.
"""

from graph.build import BuildResult, build_policy_graph
from graph.retrieve import RetrievedChunk, retrieve_related_chunks, suggest_retrieval_mode
from graph.store import PolicyGraph

__all__ = [
    "BuildResult",
    "PolicyGraph",
    "RetrievedChunk",
    "build_policy_graph",
    "retrieve_related_chunks",
    "suggest_retrieval_mode",
]
