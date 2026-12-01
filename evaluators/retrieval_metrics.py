class RetrievalMetrics:

    @staticmethod
    def recall(expected: list, retrieved: list) -> float:

        if not expected:
            raise ValueError("Expected documents cannot be empty")

        relevant = set(expected) & set(retrieved)

        return len(relevant) / len(set(expected))

    @staticmethod
    def precision_at_k(
        expected: list,
        retrieved: list,
        k: int = 3
    ) -> float:

        if k <= 0:
            raise ValueError("k must be positive")

        top_k = retrieved[:k]

        relevant = set(expected) & set(top_k)

        return len(relevant) / k

    @staticmethod
    def duplicate_rate(retrieved: list) -> float:

        if not retrieved:
            return 0.0

        duplicates = len(retrieved) - len(set(retrieved))

        return duplicates / len(retrieved)

    @staticmethod
    def reciprocal_rank(
        expected: list,
        retrieved: list
    ) -> float:

        for rank, document_id in enumerate(
            retrieved, start=1
        ):
            if document_id in expected:
                return 1 / rank

        return 0.0