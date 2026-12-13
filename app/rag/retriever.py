from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import create_vector_store


class Retriever:

    def __init__(self, vector_store=None, embedding_model=None):
        self.embedding_model = embedding_model if embedding_model is not None else EmbeddingModel()
        # Backend from VECTOR_DB (qdrant by default, or chroma); see app/rag/vector_store.py.
        self.vector_store = vector_store if vector_store is not None else create_vector_store()

    def search(self, query, top_k=5):
        """
        Search the vector store for chunks semantically related to the query.
        """

        # Convert question into an embedding
        query_embedding = self.embedding_model.embed_query(query)

        # Nearest chunks; "score" is the cosine similarity for every backend
        results = self.vector_store.search(query_embedding.tolist(), top_k=top_k)

        retrieved_chunks = []

        for result in results:
            retrieved_chunks.append({
                "text": result["text"],
                "source": result["source"],
                "page": result["page"],
                "score": result["score"]
            })

        return retrieved_chunks
