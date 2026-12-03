from deepeval.models import GPTModel
from config.settings import Settings


def create_judge():

    return GPTModel(
        model=Settings.EVALUATION_MODEL,
        temperature=Settings.EVALUATION_TEMPERATURE
    )