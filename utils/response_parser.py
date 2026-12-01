import json
from deepeval.test_case import ToolCall

class ResponseParser:

    def __init__(self, response: dict):
        self.response = response

    def get_actual_output(self) -> str:
        return self.response["output"]

    def get_intermediate_steps(self) -> list:
        return self.response["intermediateSteps"]

    def get_tool_calls(self) -> list:
        return [
            step["action"]["tool"]
            for step in self.get_intermediate_steps()
        ]

    def get_retrieved_documents(self) -> list:

        documents = []

        for step in self.get_intermediate_steps():

            if step["action"]["tool"] != "Pinecone_Vector_Store":
                continue

            observations = json.loads(step["observation"])

            for observation in observations:
                for item in observation["response"]:

                    document = json.loads(item["text"])
                    documents.append(document)

        return documents

    def get_retrieval_context(self) -> list:
        return [
            doc["pageContent"]
            for doc in self.get_retrieved_documents()
        ]

    def get_document_ids(self) -> list:
        return [
            doc["metadata"]["document_id"]
            for doc in self.get_retrieved_documents()
        ]

    def get_tenant_ids(self) -> list:
        return [
            doc["metadata"]["tenant_id"]
            for doc in self.get_retrieved_documents()
        ]
            
    def get_deepeval_tool_calls(self) -> list:

        return [
            ToolCall(
                name=step["action"]["tool"],
                input_parameters=step["action"].get("toolInput", {})
            )
            for step in self.get_intermediate_steps()
        ]

    def get_tool_arguments(self, tool_name: str) -> list:

        return [
            step["action"].get("toolInput", {})
            for step in self.get_intermediate_steps()
            if step["action"]["tool"] == tool_name
        ]