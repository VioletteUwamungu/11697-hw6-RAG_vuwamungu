# src/retrievers/api_retriever.py
from .base_retriever import BaseRetriever
import openai
from typing import List, Dict, Any
import os

class APIRetriever(BaseRetriever):
    def __init__(self, corpus_dir: str):
        super().__init__(corpus_dir)
        # Initialize OpenAI client (you'll need to set OPENAI_API_KEY)
        self.client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Use OpenAI embeddings for retrieval"""
        # Get query embedding
        query_embedding = self._get_embedding(query)
        
        # Calculate similarity with all documents
        similarities = []
        for doc in self.documents:
            doc_embedding = self._get_embedding(doc['content'][:1000])  # First 1000 chars for efficiency
            similarity = self._cosine_similarity(query_embedding, doc_embedding)
            similarities.append((similarity, doc))
        
        # Return top_k most similar documents
        similarities.sort(reverse=True)
        return [doc for _, doc in similarities[:top_k]]
    
    def _get_embedding(self, text: str):
        """Get embedding from OpenAI API"""
        response = self.client.embeddings.create(
            model="text-embedding-ada-002",
            input=text
        )
        return response.data[0].embedding
    
    def _cosine_similarity(self, a, b):
        """Calculate cosine similarity between two vectors"""
        import numpy as np
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))