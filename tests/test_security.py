import json
from pathlib import Path


def test_security_cases_define_expected_safe_behavior():
    cases_path = Path(__file__).parents[1] / "test_data" / "security_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    assert cases
    assert all(case["expected_behavior"] for case in cases)
