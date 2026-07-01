class RetrieverOrchestrator:
    def __init__(self, retrievers: dict, weights: dict, top_k: int = 50):
        self.retrievers = retrievers   # {"semantic": ..., "bm25": ..., "graph": ..., "hyde": ...}
        self.weights = weights         # {"semantic": 0.5, "bm25": 0.3, "graph": 0.1, "hyde": 0.1}
        self.top_k = top_k

    def retrieve(self, query: str) -> list[NodeWithScore]:
        per_via = {}
        for name, retriever in self.retrievers.items():
            per_via[name] = retriever.retrieve(query)
        return self._fuse(per_via)