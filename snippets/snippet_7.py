def rrf_fuse(per_via: dict, k: int = 60) -> list[NodeWithScore]:
    scores = defaultdict(float)
    for via, results in per_via.items():
        for rank, node in enumerate(results, start=1):
            scores[node.node_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])