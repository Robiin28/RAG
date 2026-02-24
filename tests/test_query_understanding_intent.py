from gateway_a.query_understanding import QueryUnderstandingClient


def test_colloquial_accident_claim_maps_to_claim_process():
    question = "if i get accident, how can i claim?"
    intent = QueryUnderstandingClient._intent_fallback(question)  # noqa: SLF001
    assert intent == "claim_process"


def test_incident_after_days_maps_to_claim_process():
    question = "incident after 20 dAYS?"
    intent = QueryUnderstandingClient._intent_fallback(question)  # noqa: SLF001
    assert intent == "claim_process"


def test_typo_phrase_maps_to_claim_process():
    question = "i got accdent 20 dyas ago how can i cliam"
    intent = QueryUnderstandingClient._intent_fallback(question)  # noqa: SLF001
    assert intent == "claim_process"


def test_claim_20_days_later_maps_to_claim_process():
    question = "can i claim 20 days later?"
    intent = QueryUnderstandingClient._intent_fallback(question)  # noqa: SLF001
    assert intent == "claim_process"


def test_claim_after_one_year_maps_to_claim_process():
    question = "can i claim after 1 year"
    intent = QueryUnderstandingClient._intent_fallback(question)  # noqa: SLF001
    assert intent == "claim_process"


def test_maximum_delay_phrase_maps_to_claim_process():
    question = "how many is the maximum delay to take incident?"
    intent = QueryUnderstandingClient._intent_fallback(question)  # noqa: SLF001
    assert intent == "claim_process"


def test_duration_normalization_equivalence_day_vs_24hr():
    day_hours = QueryUnderstandingClient._regex_duration_hours("claim after 1 day")  # noqa: SLF001
    hr_hours = QueryUnderstandingClient._regex_duration_hours("claim after 24hr")  # noqa: SLF001
    assert day_hours == 24
    assert hr_hours == 24


def test_duration_normalization_20_days_later():
    hours = QueryUnderstandingClient._regex_duration_hours("claim 20 days later")  # noqa: SLF001
    assert hours == 480


def test_duration_normalization_two_weeks():
    hours = QueryUnderstandingClient._regex_duration_hours("claim after two weeks")  # noqa: SLF001
    assert hours == 336


def test_downstream_path_equivalence_for_day_and_24hr():
    intent_a = QueryUnderstandingClient._intent_fallback("claim after 1 day")  # noqa: SLF001
    intent_b = QueryUnderstandingClient._intent_fallback("claim after 24hr")  # noqa: SLF001
    assert intent_a == intent_b == "claim_process"
