from llama_index.core.retrievers import BM25Retriever, VectorIndexRetriever
from llama_index.retrievers.bm25 import BM25Retriever as Bm25Lib

bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=10)
vector_retriever = index.as_retriever(similarity_top_k=10)

def reciprocal_rank_fusion(results_lists, k=60):
    scores = {}
    for results in results_lists:
        for rank, node in enumerate(results):
            scores[node.node.node_id] = scores.get(node.node.node_id, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])