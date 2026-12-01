import pytest

from evaluators.agent_metrics import AgentMetrics


@pytest.mark.parametrize(
    "optimal, actual, expected",
    [
        (1, 1, 1.0),
        (1, 2, 0.5),
        (1, 3, 1 / 3),
        (1, 4, 0.25),
        (2, 3, 2 / 3),
        (2, 1, 1.0),
        (1, 0, 0.0)
    ]
)
def test_step_efficiency_calculation(
    optimal,
    actual,
    expected
):

    score = AgentMetrics.step_efficiency(
        optimal_steps=optimal,
        actual_steps=actual
    )

    assert score == pytest.approx(expected)

@pytest.mark.parametrize(
    "actual_steps, expected_score",
    [
        (
            ["Verify", "Get_Status", "Cancel", "Notify"],
            1.0
        ),
        (
            ["Get_Status", "Verify", "Cancel", "Notify"],
            1.0
        ),
        (
            ["Cancel", "Verify", "Get_Status", "Notify"],
            1 / 3
        ),
        (
            ["Verify", "Get_Status", "Cancel"],
            2 / 3
        ),
        (
            [],
            0.0
        )
    ]
)
def test_plan_adherence_calculation(
    actual_steps,
    expected_score
):

    required_order = [
        ("Verify", "Cancel"),
        ("Get_Status", "Cancel"),
        ("Cancel", "Notify")
    ]

    score = AgentMetrics.plan_adherence(
        actual_steps=actual_steps,
        required_order=required_order
    )

    assert score == pytest.approx(expected_score)