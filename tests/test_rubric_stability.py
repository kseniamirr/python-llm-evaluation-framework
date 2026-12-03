
import json
from pathlib import Path

from config.settings import Settings
from evaluators.custom_contextual_relevancy import (
    CustomContextualRelevancy
)
from evaluators.statistical_metrics import (
    StatisticalMetrics
)


NUMBER_OF_RUNS = 5
HUMAN_REFERENCE_SCORE = 10 / 12


def test_rubric_stability():

    project_root = Path(__file__).resolve().parents[1]

    file_path = (
        project_root
        / "test_data"
        / "frozen"
        / "frozen_rag_004.json"
    )

    with open(file_path, encoding="utf-8") as file:
        case = json.load(file)

    scores = []
    run_results = []

    for run in range(NUMBER_OF_RUNS):

        print(f"\n========== RUBRIC RUN {run + 1} ==========")

        metric = CustomContextualRelevancy(
    "contextual_relevancy_v2.json"
)

        score = metric.measure(
            user_input=case["input"],
            retrieval_context=case["retrieval_context"]
        )

        scores.append(score)
        run_results.append(metric.is_successful())

        print(f"Score: {score:.3f}")

        print(
            f"Total Statements: {len(metric.verdicts)}"
        )

        for item in metric.verdicts:

            print(f"\nStatement: {item['statement']}")
            print(f"Verdict: {item['verdict']}")
            print(f"Reason: {item['reason']}")

    mean_score = StatisticalMetrics.mean_score(scores)

    std_dev = StatisticalMetrics.standard_deviation(
        scores
    )

    pass_rate = StatisticalMetrics.pass_rate(
        run_results
    )

    lower, upper = StatisticalMetrics.wilson_ci(
        passed=sum(run_results),
        total=len(run_results)
    )

    mean_absolute_error = sum(
        abs(score - HUMAN_REFERENCE_SCORE)
        for score in scores
    ) / len(scores)

    print("\n========== RUBRIC STABILITY REPORT ==========")

    print(f"Test Case: {case['id']}")
    print(f"Dataset: {file_path.name}")
    print(f"Judge Model: {Settings.EVALUATION_MODEL}")
    print(f"Temperature: {Settings.EVALUATION_TEMPERATURE}")
    print(f"Rubric Version: {metric.rubric['version']}")
    print(f"Threshold: {metric.threshold}")

    print(f"Total Runs: {len(scores)}")
    print(f"Passed Runs: {sum(run_results)}")
    print(f"Pass Rate: {pass_rate:.2%}")
    print(f"95% Wilson CI: [{lower:.2%}, {upper:.2%}]")

    print(f"Scores: {scores}")
    print(f"Mean Score: {mean_score:.3f}")
    print(f"Standard Deviation: {std_dev:.3f}")

    print(
        f"Human Reference Score: "
        f"{HUMAN_REFERENCE_SCORE:.3f}"
    )

    print(
        f"Mean Absolute Error: "
        f"{mean_absolute_error:.3f}"
    )

    assert len(scores) == NUMBER_OF_RUNS
    assert all(0 <= score <= 1 for score in scores)
