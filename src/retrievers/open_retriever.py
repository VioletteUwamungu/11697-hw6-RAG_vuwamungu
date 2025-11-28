# src/retrievers/open_retriever.py
from .base_retriever import BaseRetriever
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Any

class OpenRetriever(BaseRetriever):
    def __init__(self, corpus_dir: str):
        super().__init__(corpus_dir)
        # Use a lightweight sentence transformer model
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.document_embeddings = self._precompute_embeddings()
    
    def _precompute_embeddings(self):
        """Precompute embeddings for all documents"""
        texts = [doc['content'][:1000] for doc in self.documents]  # First 1000 chars
        return self.model.encode(texts)
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Use open-weight model for retrieval"""
        query_embedding = self.model.encode([query])
        
        # Calculate similarities
        similarities = []
        for i, doc in enumerate(self.documents):
            similarity = self._cosine_similarity(query_embedding[0], self.document_embeddings[i])
            similarities.append((similarity, doc))
        
        # Return top_k most similar documents
        similarities.sort(reverse=True)
        return [doc for _, doc in similarities[:top_k]]
    
    def _cosine_similarity(self, a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))