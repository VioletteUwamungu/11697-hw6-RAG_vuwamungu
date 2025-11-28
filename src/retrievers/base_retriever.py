# src/retrievers/base_retriever.py
from abc import ABC, abstractmethod
from typing import List, Dict, Any
import os

class BaseRetriever(ABC):
    def __init__(self, corpus_dir: str):
        self.corpus_dir = corpus_dir
        self.documents = self._load_documents()
    
    def _load_documents(self) -> List[Dict[str, str]]:
        """Load all text documents from corpus directory"""
        documents = []
        for filename in os.listdir(self.corpus_dir):
            if filename.endswith('.txt'):
                filepath = os.path.join(self.corpus_dir, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                documents.append({
                    'filename': filename,
                    'content': content
                })
        return documents
    
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top_k relevant documents for query"""
        pass