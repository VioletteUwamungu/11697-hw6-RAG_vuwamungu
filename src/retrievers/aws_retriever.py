import boto3
import json
import os
import pickle
import faiss  # ADD THIS IMPORT
import numpy as np  # ADD THIS IMPORT

from typing import List, Tuple
from .base_retriever import BaseRetriever

class AWSRetriever(BaseRetriever):
    def __init__(self, corpus_path: str, index_path: str):
        super().__init__(corpus_path, index_path)
        self.bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')
        self._build_index()
    
    def _get_embeddings_bedrock(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings using AWS Bedrock"""
        embeddings = []
        for text in texts:
            try:
                # Using Titan Embeddings
                response = self.bedrock_runtime.invoke_model(
                    modelId='amazon.titan-embed-text-v1',
                    body=json.dumps({'inputText': text})
                )
                response_body = json.loads(response['body'].read())
                embedding = response_body['embedding']
                embeddings.append(embedding)
            except Exception as e:
                print(f"Error getting embedding: {e}")
                # Fallback to zero vector
                embeddings.append([0.0] * 1536)
        return embeddings
    
    def _build_index(self):
        """Build FAISS index using AWS embeddings"""
        embeddings = self._get_embeddings_bedrock(self.documents)
        dimension = len(embeddings[0])
        index = faiss.IndexFlatIP(dimension)  # Using Inner Product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        embeddings_np = np.array(embeddings).astype('float32')
        faiss.normalize_L2(embeddings_np)
        index.add(embeddings_np)
        
        # Save index and documents
        faiss.write_index(index, os.path.join(self.index_path, 'aws_index.faiss'))
        with open(os.path.join(self.index_path, 'aws_documents.pkl'), 'wb') as f:
            pickle.dump(self.documents, f)
    
    def retrieve(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        """Retrieve top k documents for query"""
        # Load index and documents
        index = faiss.read_index(os.path.join(self.index_path, 'aws_index.faiss'))
        with open(os.path.join(self.index_path, 'aws_documents.pkl'), 'rb') as f:
            documents = pickle.load(f)
        
        # Get query embedding
        query_embedding = self._get_embeddings_bedrock([query])[0]
        query_embedding_np = np.array([query_embedding]).astype('float32')
        faiss.normalize_L2(query_embedding_np)
        
        # Search
        scores, indices = index.search(query_embedding_np, k)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(documents):
                results.append((documents[idx], float(score)))
        
        return results