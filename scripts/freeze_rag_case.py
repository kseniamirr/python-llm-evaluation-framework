import json

from pathlib import Path
from datetime import datetime, timezone

from clients.n8n_client import N8nClient
from config.settings import Settings
from utils.response_parser import ResponseParser
from utils.data_loader import load_test_data


def freeze_rag_case():

    cases = load_test_data("rag_cases.json")

    case = next(
        case for case in cases
        if case["id"] == "RAG_004"
    )

    client = N8nClient(Settings.N8N_CHAT_URL)

    response = client.send_message(case["input"])

    parser = ResponseParser(response)

    actual_output = parser.get_actual_output()
    retrieval_context = parser.get_retrieval_context()

    assert actual_output.strip(), "Empty response"
    assert retrieval_context, "Empty retrieval context"

    frozen_case = {
        "id": case["id"],
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "input": case["input"],
        "expected_output": case["expected_output"],
        "actual_output": actual_output,
        "retrieval_context": retrieval_context,
        "retrieved_document_ids": parser.get_document_ids()
    }

    project_root = Path(__file__).resolve().parents[1]

    output_path = (
        project_root
        / "test_data"
        / "frozen"
        / "frozen_rag_004.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "x", encoding="utf-8") as file:

        json.dump(
            frozen_case,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Frozen test case saved: {output_path}")


if __name__ == "__main__":
    freeze_rag_case()