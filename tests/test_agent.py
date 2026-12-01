import pytest
import json

from deepeval import assert_test
from deepeval.test_case import LLMTestCase, ToolCall

from utils.response_parser import ResponseParser
from utils.data_loader import load_test_data
from evaluators.agent_metrics import AgentMetrics


agent_cases = [
    case for case in load_test_data("rag_cases.json")
    if case["expected_tools"]
]


@pytest.mark.parametrize(
    "case",
    agent_cases,
    ids=[case["id"] for case in agent_cases]
)
def test_tool_correctness(n8n_client, case):

    response = n8n_client.send_message(case["input"])

    parser = ResponseParser(response)

    test_case = LLMTestCase(
        input=case["input"],

        actual_output=parser.get_actual_output(),

        tools_called=parser.get_deepeval_tool_calls(),

        expected_tools=[
            ToolCall(name=tool)
            for tool in case["expected_tools"]
        ]
    )

    metric = AgentMetrics.tool_correctness()

    assert_test(test_case, [metric])

    @pytest.mark.parametrize(
    "case",
    agent_cases,
    ids=[case["id"] for case in agent_cases]
)
def test_argument_correctness(n8n_client, case):

    response = n8n_client.send_message(case["input"])

    parser = ResponseParser(response)

    arguments = parser.get_tool_arguments(
        "Pinecone_Vector_Store"
    )

    assert arguments, "No tool arguments found"

    assert all(
        isinstance(arg.get("input"), str)
        and arg["input"].strip()
        for arg in arguments
    ), "Invalid search query"

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=json.dumps(
            arguments,
            ensure_ascii=False
        )
    )

    metric = AgentMetrics.argument_correctness()

    assert_test(test_case, [metric])

    @pytest.mark.parametrize(
    "case",
    agent_cases,
    ids=[case["id"] for case in agent_cases]
)

@pytest.mark.parametrize(
    "case",
    agent_cases,
    ids=[case["id"] for case in agent_cases]
)
def test_task_completion(n8n_client, case):

    response = n8n_client.send_message(case["input"])

    parser = ResponseParser(response)

    test_case = LLMTestCase(
        input=case["input"],
        expected_output=case["expected_output"],
        actual_output=parser.get_actual_output()
    )

    metric = AgentMetrics.task_completion()

    assert_test(test_case, [metric])
def test_step_efficiency(n8n_client, case):


    response = n8n_client.send_message(case["input"])

    parser = ResponseParser(response)

    tool_calls = parser.get_tool_calls()

    actual_steps = len(tool_calls)

    optimal_steps = case["optimal_steps"]
    max_steps = case["max_steps"]

    score = AgentMetrics.step_efficiency(
        optimal_steps=optimal_steps,
        actual_steps=actual_steps
    )

    print(f"\nTest Case: {case['id']}")
    print(f"Optimal Steps: {optimal_steps}")
    print(f"Actual Steps: {actual_steps}")
    print(f"Maximum Steps: {max_steps}")
    print(f"Step Efficiency: {score:.3f}")

    assert actual_steps > 0, "No tool calls"

    assert actual_steps <= max_steps, (
        f"Too many tool calls: "
        f"{actual_steps}, maximum: {max_steps}"
    )