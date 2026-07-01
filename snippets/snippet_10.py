"""
Pattern 9 — Index-Aware Retrieval · Episode 4: Architecture
Reference skeleton + decision matrix.

Principle: do NOT activate every layer by default.
Pick the components that pay off for your (content type, question type) pair.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Iterable, Protocol, Sequence


# ----------------------------------------------------------------------
# 1. Domain enums: content type and question type
# ----------------------------------------------------------------------

class ContentType(str, Enum):
    STRUCTURED_LONG = "structured_long"   # legal, medical, regulatory PDFs
    LONG_EXPLORATORY = "long_exploratory"  # books, manuals, research papers
    FACETED_CATALOG = "faceted_catalog"    # products, tickets, internal docs
    SHORT_FACTUAL = "short_factual"        # FAQs, knowledge base snippets


class QuestionType(str, Enum):
    PRECISION = "precision"        # exact answer expected
    EXPLORATORY = "exploratory"    # breadth-first
    FACETED = "faceted"            # filter-driven ("show docs from Q3 2024")
    MULTI_HOP = "multi_hop"        # requires joining chunks


# ----------------------------------------------------------------------
# 2. Pluggable components (Protocol-based, all optional)
# ----------------------------------------------------------------------

class Component(Protocol):
    name: str
    def __call__(self, query: str, candidates: Sequence[str]) -> Sequence[str]: ...


class MetadataFilter:
    """Layer 1: filter by metadata BEFORE retrieval."""
    name = "metadata_filter"

    def __init__(self, allowed_sources: Iterable[str]) -> None:
        self.allowed = set(allowed_sources)

    def __call__(self, query: str, candidates: Sequence[str]) -> Sequence[str]:
        # In a real impl: query would carry a filter dict parsed upstream.
        return [c for c in candidates if not c.startswith("[BLOCKED]")]


class QueryRewriter:
    """Layer 2: expand / decompose the query."""
    name = "query_rewriter"

    def __call__(self, query: str, candidates: Sequence[str]) -> Sequence[str]:
        # Pretend we expanded 'GDPR art. 17' → ['GDPR article 17', 'right to erasure'].
        expanded = [f"{query} (paraphrased)"]
        return candidates + expanded


class HybridRetriever:
    """Layer 3: lexical + dense fusion over a multi-index."""
    name = "hybrid_retriever"

    def __call__(self, query: str, candidates: Sequence[str]) -> Sequence[str]:
        # Real impl would call BM25 + a vector index and RRF-fuse.
        return sorted(candidates, key=lambda c: -len(c))[:5]


class Reranker:
    """Layer 4: post-retrieval rerank."""
    name = "reranker"

    def __call__(self, query: str, candidates: Sequence[str]) -> Sequence[str]:
        # Placeholder: rank by lexical overlap with the query.
        q_tokens = set(query.lower().split())
        return sorted(
            candidates,
            key=lambda c: -len(q_tokens & set(c.lower().split())),
        )


# ----------------------------------------------------------------------
# 3. Decision matrix
# ------------------------------------------------------------------------

@dataclass(frozen=True)
class Profile:
    """Which components to enable for a given (content, question) cell."""
    use_metadata_filter: bool = False
    use_query_rewriter:  bool = False
    use_hybrid_retriever: bool = True   # baseline
    use_reranker:        bool = False


DECISION_MATRIX: dict[tuple[ContentType, QuestionType], Profile] = {
    (ContentType.STRUCTURED_LONG,   QuestionType.PRECISION):
        Profile(use_metadata_filter=True, use_query_rewriter=False,
                use_hybrid_retriever=True, use_reranker=True),

    (ContentType.LONG_EXPLORATORY,  QuestionType.EXPLORATORY):
        Profile(use_metadata_filter=False, use_query_rewriter=True,
                use_hybrid_retriever=True, use_reranker=True),

    (ContentType.FACETED_CATALOG,   QuestionType.FACETED):
        Profile(use_metadata_filter=True, use_query_rewriter=False,
                use_hybrid_retriever=False, use_reranker=False),

    (ContentType.SHORT_FACTUAL,     QuestionType.PRECISION):
        Profile(use_metadata_filter=False, use_query_rewriter=False,
                use_hybrid_retriever=False, use_reranker=False),

    (ContentType.STRUCTURED_LONG,   QuestionType.MULTI_HOP):
        Profile(use_metadata_filter=True, use_query_rewriter=True,
                use_hybrid_retriever=True, use_reranker=True),
}


def select_profile(content: ContentType, question: QuestionType) -> Profile:
    if (content, question) not in DECISION_MATRIX:
        # Safe default: minimal layers, no surprises.
        return Profile()
    return DECISION_MATRIX[(content, question)]


# ----------------------------------------------------------------------
# 4. Pipeline skeleton — only builds the layers the profile enables
# ----------------------------------------------------------------------

@dataclass
class RetrievalPipeline:
    profile: Profile
    components: list[Component] = field(default_factory=list)

    @classmethod
    def build(
        cls,
        content: ContentType,
        question: QuestionType,
        *,
        allowed_sources: Iterable[str] = (),
    ) -> "RetrievalPipeline":
        profile = select_profile(content, question)
        components: list[Component] = []
        if profile.use_metadata_filter:
            components.append(MetadataFilter(allowed_sources))
        if profile.use_query_rewriter:
            components.append(QueryRewriter())
        if profile.use_hybrid_retriever:
            components.append(HybridRetriever())
        if profile.use_reranker:
            components.append(Reranker())
        return cls(profile=profile, components=components)

    def retrieve(self, query: str, raw_candidates: Sequence[str]) -> list[str]:
        candidates: Sequence[str] = list(raw_candidates)
        for comp in self.components:
            candidates = comp(query, candidates)
        return list(candidates)


# ----------------------------------------------------------------------
# 5. Demo
# ----------------------------------------------------------------------

if __name__ == "__main__":
    samples = [
        (ContentType.STRUCTURED_LONG,  QuestionType.PRECISION,
         ["[BLOCKED] draft", "Art. 17 GDPR — right to erasure", "Glossary: erasure = deletion"]),
        (ContentType.FACETED_CATALOG,  QuestionType.FACETED,
         ["[BLOCKED] old SKU", "Laptop X — 2024 Q3", "Laptop Y — 2024 Q2"]),
    ]

    for content, qtype, docs in samples:
        pipe = RetrievalPipeline.build(
            content, qtype, allowed_sources=["gdpr", "catalog"]
        )
        result = pipe.retrieve(query="GDPR article 17 erasure", raw_candidates=docs)
        active = [c.name for c in pipe.components]
        print(f"{content.value} / {qtype.value}: {active} -> {result}")