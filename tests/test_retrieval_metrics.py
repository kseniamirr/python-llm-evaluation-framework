import pytest

from evaluators.retrieval_metrics import RetrievalMetrics


EXPECTED = [
    "refund_policy_001",
    "cancellation_policy_001"
]

RETRIEVED = [
    "refund_policy_001",
    "delivery_policy_001",
    "cancellation_policy_001"
]


def test_document_recall():

    score = RetrievalMetrics.recall(
        EXPECTED, RETRIEVED
    )

    assert score == 1.0


def test_document_precision():

    score = RetrievalMetrics.precision_at_k(
        EXPECTED, RETRIEVED, k=3
    )

    assert score == pytest.approx(2 / 3)


def test_duplicate_rate():

    score = RetrievalMetrics.duplicate_rate(
        RETRIEVED
    )

    assert score == 0.0


def test_reciprocal_rank():

    score = RetrievalMetrics.reciprocal_rank(
        EXPECTED, RETRIEVED
    )

    assert score == 1.0