
import json
from pathlib import Path


def load_rubric(filename: str) -> dict:

    project_root = Path(__file__).resolve().parents[1]

    file_path = project_root / "rubrics" / filename

    with open(file_path, encoding="utf-8") as file:
        return json.load(file)
