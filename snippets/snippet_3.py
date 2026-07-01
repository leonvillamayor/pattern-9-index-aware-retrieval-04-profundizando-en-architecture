from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.postgres import PGVectorStore

vector_store = PGVectorStore.from_params(
    database="rag_db",
    host="localhost",
    port=5432,
    user="ml",
    password="...",
    table_name="alexander_corpus",
    embed_dim=1536,
)

storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context,
    # alpha=0.5 activa hybrid search dentro de pgvector + tsvector
)

retriever = index.as_retriever(
    vector_store_query_mode="hybrid",
    alpha=0.5,
    similarity_top_k=10,
)