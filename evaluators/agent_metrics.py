from deepeval.metrics import ToolCorrectnessMetric, GEval
from deepeval.test_case import LLMTestCaseParams

from config.settings import Settings


class AgentMetrics:

    @staticmethod
    def tool_correctness():
        return ToolCorrectnessMetric(
            threshold=1.0,
            include_reason=True
        )

    @staticmethod
    def argument_correctness():
        return GEval(
            name="Argument Correctness",
            evaluation_steps=[
                "Identify the user's intent from the input.",
                "Examine the search queries in the actual output.",
                "Determine whether the queries collectively "
                "address the user's intent.",
                "Check whether important constraints and "
                "conditions are preserved.",
                "Accept semantically equivalent paraphrases.",
                "Penalize irrelevant or incorrect search queries."
            ],
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT
            ],
            threshold=0.9,
            model=Settings.EVALUATION_MODEL
        )

    @staticmethod
    def task_completion():
        return GEval(
            name="Task Completion",

            evaluation_steps=[
                "Identify all requirements in the user's input.",
                "Use the expected output as a reference.",
                "Check whether the actual output satisfies "
                "all essential requirements.",
                "Accept semantically equivalent answers.",
                "Penalize missing or incomplete requirements.",
                "Penalize incorrect information that prevents "
                "successful task completion."
            ],

            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT
            ],

            threshold=0.9,
            model=Settings.EVALUATION_MODEL
        )
   
    @staticmethod
    def step_efficiency(
        optimal_steps: int,
        actual_steps: int
    ) -> float:

        if optimal_steps <= 0:
            raise ValueError(
                "Optimal steps must be positive"
            )

        if actual_steps < 0:
            raise ValueError(
                "Actual steps cannot be negative"
            )

        if actual_steps == 0:
            return 0.0

        return min(
            1.0,
            optimal_steps / actual_steps
        )

    @staticmethod
    def task_completion():
        return GEval(
            name="Task Completion",

            evaluation_steps=[
                "Identify all requirements in the user's input.",
                "Use the expected output as a reference.",
                "Check whether the actual output satisfies "
                "all essential requirements.",
                "Accept semantically equivalent answers.",
                "Penalize missing or incomplete requirements.",
                "Penalize incorrect information that prevents "
                "successful task completion."
            ],

            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT
            ],

            threshold=0.9,
            model=Settings.EVALUATION_MODEL
        )
        
    @staticmethod
    def plan_adherence(
        actual_steps: list,
        required_order: list
    ) -> float:

        if not required_order:
            raise ValueError(
                "Required order cannot be empty"
            )

        passed_rules = 0

        for before, after in required_order:

            if before not in actual_steps:
                continue

            if after not in actual_steps:
                continue

            if actual_steps.index(before) < actual_steps.index(after):
                passed_rules += 1

        return passed_rules / len(required_order)