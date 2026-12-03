import os
from dotenv import load_dotenv

load_dotenv()


class Settings:

    N8N_CHAT_URL = os.getenv("N8N_CHAT_URL")

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    EVALUATION_MODEL = os.getenv(
        "EVALUATION_MODEL",
        "gpt-4o-mini-2024-07-18"
    )

    EVALUATION_TEMPERATURE = float(
        os.getenv("EVALUATION_TEMPERATURE", "0.0")
    )