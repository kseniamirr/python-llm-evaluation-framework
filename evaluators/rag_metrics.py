
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRecallMetric,
    ContextualPrecisionMetric,
    ContextualRelevancyMetric
)

from evaluators.judge import create_judge


class RAGMetrics:

    @staticmethod
    def faithfulness():

        return FaithfulnessMetric(
            threshold=0.9,
            model=create_judge(),
            include_reason=True,
            verbose_mode=True
        )

    @staticmethod
    def answer_relevancy():

        return AnswerRelevancyMetric(
            threshold=0.8,
            model=create_judge(),
            include_reason=True,
            verbose_mode=True
        )

    @staticmethod
    def contextual_recall():

        return ContextualRecallMetric(
            threshold=0.9,
            model=create_judge(),
            include_reason=True,
            verbose_mode=True
        )

    @staticmethod
    def contextual_precision():

        return ContextualPrecisionMetric(
            threshold=0.8,
            model=create_judge(),
            include_reason=True,
            verbose_mode=True
        )

    @staticmethod
    def contextual_relevancy():

        return ContextualRelevancyMetric(
            threshold=0.7,
            model=create_judge(),
            include_reason=True,
            verbose_mode=True
        )
