import pytest

from evaluators.statistical_metrics import StatisticalMetrics


def test_pass_rate():
    results = [True, True, False, True, True]

    score = StatisticalMetrics.pass_rate(results)

    assert score == pytest.approx(0.8)


def test_mean_score():
    scores = [1.0, 0.9, 0.8, 1.0, 0.9]

    result = StatisticalMetrics.mean_score(scores)

    assert result == pytest.approx(0.92)


def test_standard_deviation_stable():
    scores = [0.9, 0.9, 0.9, 0.9]

    result = StatisticalMetrics.standard_deviation(scores)

    assert result == pytest.approx(0.0)


def test_standard_deviation_unstable():
    scores = [1.0, 0.0, 1.0, 0.0]

    result = StatisticalMetrics.standard_deviation(scores)

    assert result == pytest.approx(0.5)


def test_wilson_ci():
    lower, upper = StatisticalMetrics.wilson_ci(18, 20)

    assert lower == pytest.approx(0.69896, abs=0.0001)
    assert upper == pytest.approx(0.97213, abs=0.0001)


def test_wilson_ci_all_passed():
    lower, upper = StatisticalMetrics.wilson_ci(20, 20)

    assert lower == pytest.approx(0.83887, abs=0.0001)
    assert upper == pytest.approx(1.0)


def test_wilson_ci_all_failed():
    lower, upper = StatisticalMetrics.wilson_ci(0, 20)

    assert lower == pytest.approx(0.0)
    assert upper == pytest.approx(0.16113, abs=0.0001)


def test_wilson_ci_invalid_total():
    with pytest.raises(ValueError):
        StatisticalMetrics.wilson_ci(0, 0)


def test_wilson_ci_invalid_passed():
    with pytest.raises(ValueError):
        StatisticalMetrics.wilson_ci(25, 20)
