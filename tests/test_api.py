def test_agent_api_smoke(n8n_client):

    response = n8n_client.send_message(
        "What is your refund policy?"
    )

    assert "output" in response
    assert isinstance(response["output"], str)
    assert response["output"].strip()
    assert "intermediateSteps" in response