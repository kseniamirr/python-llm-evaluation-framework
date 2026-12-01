import pytest

from clients.n8n_client import N8nClient
from config.settings import Settings


@pytest.fixture(scope="session")
def n8n_client():
    return N8nClient(Settings.N8N_CHAT_URL)