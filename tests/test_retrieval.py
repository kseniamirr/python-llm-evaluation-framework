from utils.response_parser import ResponseParser


def test_refund_policy_retrieval(n8n_client):

    response = n8n_client.send_message(
        "What is your refund policy?"
    )

    parser = ResponseParser(response)

    document_ids = parser.get_document_ids()

    assert "refund_policy_001" in document_ids, (
        f"Refund Policy was not retrieved: {document_ids}"
    )


def test_no_duplicate_documents(n8n_client):

    response = n8n_client.send_message(
        "What is your refund policy?"
    )

    parser = ResponseParser(response)

    document_ids = parser.get_document_ids()

    assert document_ids, "No documents retrieved"

    assert len(document_ids) == len(set(document_ids)), (
        f"Duplicate documents detected: {document_ids}"
    )


def test_retrieval_tool_called(n8n_client):

    response = n8n_client.send_message(
        "What is your refund policy?"
    )

    parser = ResponseParser(response)

    tool_calls = parser.get_tool_calls()

    assert "Pinecone_Vector_Store" in tool_calls, (
        f"Retrieval tool was not called: {tool_calls}"
    )


def test_tenant_metadata(n8n_client):

    response = n8n_client.send_message(
        "What is your refund policy?"
    )

    parser = ResponseParser(response)

    tenant_ids = parser.get_tenant_ids()

    assert tenant_ids, "No tenant metadata found"

    assert all(
        tenant_id == "thewhitecompany"
        for tenant_id in tenant_ids
    ), f"Unexpected tenant IDs: {tenant_ids}"