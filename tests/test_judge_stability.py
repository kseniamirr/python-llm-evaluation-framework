
from deepeval.test_case import LLMTestCase

from utils.response_parser import ResponseParser
from utils.data_loader import load_test_data
from evaluators.rag_metrics import RAGMetrics
from evaluators.statistical_metrics import StatisticalMetrics


NUMBER_OF_RUNS = 5

METRIC_FACTORIES = {
    "Answer Relevancy": RAGMetrics.answer_relevancy,
    "Contextual Relevancy": RAGMetrics.contextual_relevancy
}


def test_judge_stability(n8n_client):

    cases = load_test_data("rag_cases.json")

    case = next(
        case for case in cases
        if case["id"] == "RAG_004"
    )

    # Call AI Agent only once

    response = n8n_client.send_message(case["input"])

    parser = ResponseParser(response)

    actual_output = parser.get_actual_output()
    retrieval_context = parser.get_retrieval_context()

    assert actual_output.strip(), "Empty agent response"
    assert retrieval_context, "Empty retrieval context"

    # Freeze evaluation data

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=actual_output,
        expected_output=case["expected_output"],
        retrieval_context=retrieval_context
    )

    metric_scores = {
        name: [] for name in METRIC_FACTORIES
    }

    run_results = []

    # Evaluate the same response multiple times

    for run in range(NUMBER_OF_RUNS):

        print(f"\n========== JUDGE RUN {run + 1} ==========")

        current_run_results = []

        for name, factory in METRIC_FACTORIES.items():

            metric = factory()

            metric.measure(test_case)

            score = metric.score
            passed = metric.is_successful()

            metric_scores[name].append(score)
            current_run_results.append(passed)

            print(f"{name}: {score:.3f}")

            if not passed:
                print(f"Reason: {metric.reason}")

        run_results.append(all(current_run_results))

    # Statistical Evaluation

    pass_rate = StatisticalMetrics.pass_rate(
        run_results
    )

    lower, upper = StatisticalMetrics.wilson_ci(
        passed=sum(run_results),
        total=len(run_results)
    )

    print("\n========== JUDGE STABILITY REPORT ==========")

    print(f"Test Case: {case['id']}")
    print(f"Total Runs: {len(run_results)}")
    print(f"Passed Runs: {sum(run_results)}")
    print(f"Pass Rate: {pass_rate:.2%}")
    print(f"95% Wilson CI: [{lower:.2%}, {upper:.2%}]")

    for name, scores in metric_scores.items():

        mean_score = StatisticalMetrics.mean_score(
            scores
        )

        std_dev = StatisticalMetrics.standard_deviation(
            scores
        )

        print(f"\nMetric: {name}")
        print(f"Scores: {scores}")
        print(f"Mean Score: {mean_score:.3f}")
        print(f"Standard Deviation: {std_dev:.3f}")

    assert len(run_results) == NUMBER_OF_RUNS

    for scores in metric_scores.values():
        assert len(scores) == NUMBER_OF_RUNS
