from gateway_a.mode_decision import decide_mode


def test_mode_grounded_for_strong_evidence():
    chunks = [
        {"chunk_id": "c1", "text": "deductible waiting period", "rerank_score": 0.95},
        {"chunk_id": "c2", "text": "collision deductible is $500", "rerank_score": 0.88},
    ]
    result = decide_mode(
        intent="policy_qa",
        risk_level="low",
        reranked_chunks=chunks,
        keywords=["collision", "deductible"],
        evidence_sufficient=True,
        required_structured_data_missing=False,
        has_tool_data=False,
    )
    assert result["mode"] == "grounded"


def test_mode_hybrid_for_partial_evidence():
    chunks = [{"chunk_id": "c1", "text": "claim process timeline", "rerank_score": 0.45}]
    result = decide_mode(
        intent="claim_process",
        risk_level="low",
        reranked_chunks=chunks,
        keywords=["documents", "timeline", "process"],
        evidence_sufficient=False,
        required_structured_data_missing=False,
        has_tool_data=False,
    )
    assert result["mode"] in {"hybrid", "general"}


def test_mode_escalate_for_high_risk_and_missing_data():
    result = decide_mode(
        intent="eligibility_check",
        risk_level="high",
        reranked_chunks=[],
        keywords=["injury", "legal"],
        evidence_sufficient=False,
        required_structured_data_missing=True,
        has_tool_data=False,
    )
    assert result["mode"] == "escalate"

