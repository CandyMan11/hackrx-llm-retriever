"""LangGraph controller for one policy document.

The graph is built outside this package's per-question loop. FastAPI calls
``answer_questions`` once the FAISS index and PolicyGraph already exist.
"""

from workflows.policy_qa import PolicyDeps, answer_questions, compile_policy_workflow, load_policy_graph
from workflows.state import ABSTAIN_ANSWER

__all__ = [
    "ABSTAIN_ANSWER",
    "PolicyDeps",
    "answer_questions",
    "compile_policy_workflow",
    "load_policy_graph",
]
