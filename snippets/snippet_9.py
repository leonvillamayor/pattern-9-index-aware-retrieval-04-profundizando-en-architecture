from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    PromptTemplate,
)
from llama_index.core.query_engine import TransformQueryEngine
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.retrievers import (
    VectorIndexRetriever,
    BM25Retriever,
    QueryFusionRetriever,
)
from llama_index.core.graph_stores import SimpleGraphStore
from llama_index.core import KnowledgeGraphIndex
from llama_index.core.response_synthesizers import get_response_synthesizer

# --- 1. Carga e indexación base (libro de Alejandro Magno) ---
documents = SimpleDirectoryReader("alexander_corpus").load_data()

# --- 2. Hybrid search: alpha configurable ---
vector_retriever = VectorIndexRetriever(
    index=VectorStoreIndex.from_documents(documents),
    similarity_top_k=10,
)
bm25_retriever = BM25Retriever.from_defaults(
    docstore=vector_retriever.docstore, similarity_top_k=10
)
hybrid_retriever = QueryFusionRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    similarity_top_k=10,
    alpha=0.5,  # 0.0 = BM25 puro, 1.0 = vector puro
    num_queries=1,
)

# --- 3. Query expansion vía prompt template ---
expansion_prompt = PromptTemplate(
    "Dada la pregunta del usuario, genera una versión expandida que "
    "traduzca términos coloquiales al vocabulario técnico del corpus.\n"
    "Pregunta: {query_str}\nVersión expandida: "
)
expansion_transform = TransformQueryEngine(
    query_engine=None,  # se asigna tras crear el query engine base
    query_transform=expansion_prompt,
)

# --- 4. HyDE pluggable (solo si la pregunta no encaja con el corpus) ---
hyde_transform = HyDEQueryTransform(include_original=True)

# --- 5. GraphRAG opcional con Neo4j ---
USE_NEO4J = False  # cambia a True si tienes grafo de dominio

if USE_NEO4J:
    from llama_index.graph_stores.neo4j import Neo4jGraphStore
    graph_store = Neo4jGraphStore(
        username="neo4j", password="pwd",
        url="bolt://localhost:7687", database="alexander",
    )
    kg_index = KnowledgeGraphIndex.from_documents(
        documents, graph_store=graph_store, max_triplets_per_chunk=5
    )
    retriever = kg_index.as_retriever(similarity_top_k=10)
else:
    retriever = hybrid_retriever

# --- 6. Composición final ---
query_engine = VectorStoreIndex.from_documents(documents).as_query_engine(
    retriever=retriever,
    response_synthesizer=get_response_synthesizer(),
)