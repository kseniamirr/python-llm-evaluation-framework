import requests
import uuid


class N8nClient:

    def __init__(self, base_url: str):
        self.base_url = base_url

    def send_message(self, message: str) -> dict:

        payload = {
            "action": "sendMessage",
            "sessionId": str(uuid.uuid4()),
            "chatInput": message
        }

        response = requests.post(
            self.base_url,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        return response.json()