
from deepeval.test_case import LLMTestCase

from utils.response_parser import ResponseParser
from utils.data_loader import load_test_data
from evaluators.rag_metrics import RAGMetrics
from evaluators.statistical_metrics import StatisticalMetrics


NUMBER_OF_RUNS = 5

METRIC_FACTORIES = {
    "Faithfulness": RAGMetrics.faithfulness,
    "Answer Relevancy": RAGMetrics.answer_relevancy,
    "Contextual Recall": RAGMetrics.contextual_recall,
    "Contextual Precision": RAGMetrics.contextual_precision,
    "Contextual Relevancy": RAGMetrics.contextual_relevancy
}


def test_rag_stability(n8n_client):

    cases = load_test_data("rag_cases.json")

    case = next(
        case for case in cases
        if case["id"] == "RAG_004"
    )

    run_results = []

    metric_scores = {
        name: [] for name in METRIC_FACTORIES
    }

    for run in range(NUMBER_OF_RUNS):

        print(f"\n========== RUN {run + 1} ==========")

        response = n8n_client.send_message(
            case["input"]
        )

        parser = ResponseParser(response)

        actual_output = parser.get_actual_output()
        retrieval_context = parser.get_retrieval_context()

        test_case = LLMTestCase(
            input=case["input"],
            actual_output=actual_output,
            expected_output=case["expected_output"],
            retrieval_context=retrieval_context
        )

        current_run_results = []

        print(f"Actual Output: {actual_output}")
        print(f"Documents: {parser.get_document_ids()}")

        for name, factory in METRIC_FACTORIES.items():

            metric = factory()

            metric.measure(test_case)

            score = metric.score
            passed = metric.is_successful()

            metric_scores[name].append(score)
            current_run_results.append(passed)

            print(
                f"{name}: {score:.3f} | "
                f"{'PASS' if passed else 'FAIL'}"
            )

            if not passed:
                print(f"Reason: {metric.reason}")

        run_passed = (
            bool(actual_output.strip())
            and bool(retrieval_context)
            and all(current_run_results)
        )

        run_results.append(run_passed)

        print(
            f"Run Result: "
            f"{'PASS' if run_passed else 'FAIL'}"
        )

    # Statistical Evaluation

    pass_rate = StatisticalMetrics.pass_rate(
        run_results
    )

    lower, upper = StatisticalMetrics.wilson_ci(
        passed=sum(run_results),
        total=len(run_results)
    )

    print("\n========== STABILITY REPORT ==========")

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

    # Verify that all planned runs were completed

    assert len(run_results) == NUMBER_OF_RUNS

    for scores in metric_scores.values():
        assert len(scores) == NUMBER_OF_RUNS
