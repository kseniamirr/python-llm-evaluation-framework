
from statistics import mean, pstdev
from math import sqrt


class StatisticalMetrics:

    @staticmethod
    def pass_rate(results: list[bool]) -> float:
        if not results:
            raise ValueError("Results cannot be empty")

        return sum(results) / len(results)

    @staticmethod
    def mean_score(scores: list[float]) -> float:
        if not scores:
            raise ValueError("Scores cannot be empty")

        return mean(scores)

    @staticmethod
    def standard_deviation(scores: list[float]) -> float:
        if not scores:
            raise ValueError("Scores cannot be empty")

        return pstdev(scores)

    @staticmethod
    def wilson_ci(
        passed: int,
        total: int,
        z: float = 1.96
    ) -> tuple[float, float]:

        if total <= 0:
            raise ValueError("Total must be positive")

        if passed < 0 or passed > total:
            raise ValueError("Invalid passed count")

        if z <= 0:
            raise ValueError("Z must be positive")

        p = passed / total

        denominator = 1 + z**2 / total

        center = (
            p + z**2 / (2 * total)
        ) / denominator

        margin = (
            z * sqrt(
                p * (1 - p) / total
                + z**2 / (4 * total**2)
            )
        ) / denominator

        lower = max(0.0, center - margin)
        upper = min(1.0, center + margin)

        return lower, upper
