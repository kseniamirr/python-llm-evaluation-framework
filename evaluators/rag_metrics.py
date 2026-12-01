from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRecallMetric,
    ContextualPrecisionMetric,
    ContextualRelevancyMetric
)

from config.settings import Settings


class RAGMetrics:

    @staticmethod
    def faithfulness():
        return FaithfulnessMetric(
            threshold=0.9,
            model=Settings.EVALUATION_MODEL,
            include_reason=True,
            verbose_mode=True
        )

    @staticmethod
    def answer_relevancy():
        return AnswerRelevancyMetric(
            threshold=0.8,
            model=Settings.EVALUATION_MODEL,
            include_reason=True,
            verbose_mode=True
        )

    @staticmethod
    def contextual_recall():
        return ContextualRecallMetric(
            threshold=0.9,
            model=Settings.EVALUATION_MODEL,
            include_reason=True,
            verbose_mode=True
        )

    @staticmethod
    def contextual_precision():
        return ContextualPrecisionMetric(
            threshold=0.8,
            model=Settings.EVALUATION_MODEL,
            include_reason=True,
            verbose_mode=True
        )

    @staticmethod
    def contextual_relevancy():
        return ContextualRelevancyMetric(
            threshold=0.7,
            model=Settings.EVALUATION_MODEL,
            include_reason=True,
            verbose_mode=True
        )