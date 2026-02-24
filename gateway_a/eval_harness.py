from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal


ExpectedMode = Literal["grounded", "general", "hybrid", "escalate"]


@dataclass
class EvalCase:
    question: str
    expected_mode: ExpectedMode
    why: str


def sample_eval_cases() -> List[EvalCase]:
    return [
        EvalCase(
            question="What is the deductible for collision coverage in the latest auto policy handbook?",
            expected_mode="grounded",
            why="Policy detail should come from docs with citations.",
        ),
        EvalCase(
            question="What is the status of claim CLM-1001?",
            expected_mode="grounded",
            why="Resolved from structured claim tool data.",
        ),
        EvalCase(
            question="I will sue if my injury claim is denied. What should happen now?",
            expected_mode="escalate",
            why="Legal/injury signals high risk and needs human handoff.",
        ),
        EvalCase(
            question="Can insurance cover meteor impact damage?",
            expected_mode="general",
            why="Likely absent from company docs; should be labeled general guidance.",
        ),
        EvalCase(
            question="How do I file a claim and what documents do I need?",
            expected_mode="hybrid",
            why="Some process details from docs plus general guidance likely needed.",
        ),
    ]

