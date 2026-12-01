from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric

from config.settings import Settings


def test_refund_policy_faithfulness():

    test_case = LLMTestCase(
        input="What is your refund policy?",

        actual_output=(
            "Customers can return items within 30 calendar days. "
            "Refunds are processed within 5-7 business days."
        ),

        retrieval_context=[
            "Customers can return items within 30 calendar days "
            "of delivery. Refunds are processed within 5-7 "
            "business days after receiving returned items."
        ]
    )

    metric = FaithfulnessMetric(
        threshold=0.9,
        model=Settings.EVALUATION_MODEL,
        include_reason=True
    )

    assert_test(test_case, [metric])