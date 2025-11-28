import os
import faiss
import pickle
import boto3
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
from typing import List, Tuple

class BaseRetriever:
    def __init__(self, corpus_path: str, index_path: str):
        self.corpus_path = corpus_path
        self.index_path = index_path
        self.documents = self._load_documents()
        
    def _load_documents(self) -> List[str]:
        """Load and chunk documents from corpus directory"""
        documents = []
        for filename in os.listdir(self.corpus_path):
            if filename.endswith('.txt'):
                with open(os.path.join(self.corpus_path, filename), 'r', encoding='utf-8') as f:
                    content = f.read()
                    # Simple chunking - you can make this more sophisticated
                    chunks = self._chunk_text(content, chunk_size=500, overlap=50)
                    documents.extend(chunks)
        return documents
    
    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            chunks.append(chunk)
        return chunks