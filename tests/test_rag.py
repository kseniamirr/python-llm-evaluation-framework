import pytest

from deepeval import assert_test
from deepeval.test_case import LLMTestCase

from utils.response_parser import ResponseParser
from utils.data_loader import load_test_data
from evaluators.rag_metrics import RAGMetrics


rag_cases = [
    case for case in load_test_data("rag_cases.json")
    if case["category"] in ["single_hop", "multi_hop"]
]


@pytest.mark.parametrize(
    "case",
    rag_cases,
    ids=[case["id"] for case in rag_cases]
)
def test_rag_evaluation(n8n_client, case):

    response = n8n_client.send_message(case["input"])

    parser = ResponseParser(response)

    actual_output = parser.get_actual_output()
    retrieval_context = parser.get_retrieval_context()

    assert actual_output.strip(), "Empty agent response"
    assert retrieval_context, "No retrieval context found"

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=actual_output,
        expected_output=case["expected_output"],
        retrieval_context=retrieval_context
    )

    metrics = [
        RAGMetrics.faithfulness(),
        RAGMetrics.answer_relevancy(),
        RAGMetrics.contextual_recall(),
        RAGMetrics.contextual_precision(),
        RAGMetrics.contextual_relevancy()
    ]
    print("\nActual Output:")
    print(actual_output)

    print("\nRetrieved Document IDs:")
    print(parser.get_document_ids())

    print("\nRetrieval Context:")
    for context in retrieval_context:
        print(context)
        
    assert_test(test_case, metrics)