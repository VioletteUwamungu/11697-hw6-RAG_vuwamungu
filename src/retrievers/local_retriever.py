from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os
from typing import List, Tuple
from .base_retriever import BaseRetriever

class LocalRetriever(BaseRetriever):
    def __init__(self, corpus_path: str, index_path: str, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        super().__init__(corpus_path, index_path)
        self._build_index()
    
    def _build_index(self):
        """Build FAISS index using local sentence transformer model"""
        embeddings = self.model.encode(self.documents, show_progress_bar=True)
        
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        
        # Normalize embeddings for cosine similarity
        embeddings_np = embeddings.astype('float32')
        faiss.normalize_L2(embeddings_np)
        index.add(embeddings_np)
        
        # Save index and documents
        faiss.write_index(index, os.path.join(self.index_path, 'local_index.faiss'))
        with open(os.path.join(self.index_path, 'local_documents.pkl'), 'wb') as f:
            pickle.dump(self.documents, f)
    
    def retrieve(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        """Retrieve top k documents for query"""
        # Load index and documents
        index = faiss.read_index(os.path.join(self.index_path, 'local_index.faiss'))
        with open(os.path.join(self.index_path, 'local_documents.pkl'), 'rb') as f:
            documents = pickle.load(f)
        
        # Get query embedding
        query_embedding = self.model.encode([query])
        query_embedding_np = query_embedding.astype('float32')
        faiss.normalize_L2(query_embedding_np)
        
        # Search
        scores, indices = index.search(query_embedding_np, k)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(documents):
                results.append((documents[idx], float(score)))
        
        return results