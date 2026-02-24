from gateway_a.eval_harness import sample_eval_cases


def test_eval_harness_has_expected_modes():
    cases = sample_eval_cases()
    modes = {c.expected_mode for c in cases}
    assert "grounded" in modes
    assert "general" in modes
    assert "hybrid" in modes
    assert "escalate" in modes
    assert len(cases) >= 5

