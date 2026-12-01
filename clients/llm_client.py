from openai import OpenAI
from config.settings import OPENAI_MODEL


class LLMClient:

    def __init__(self):
        self.client = OpenAI()

    def generate(self, prompt: str) -> str:
        response = self.client.responses.create(
            model=OPENAI_MODEL,
            input=prompt
        )

        return response.output_text