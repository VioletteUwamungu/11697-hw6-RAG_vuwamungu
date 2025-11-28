import boto3
import json
from typing import List, Tuple

class AWSGenerator:
    def __init__(self):
        self.bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')
        self.model_id = 'anthropic.claude-3-haiku-20240307-v1:0'
    
    def generate(self, question: str, context: List[Tuple[str, float]]) -> str:
        """Generate answer using AWS Bedrock with retrieved context"""
        if not context:
            return "No relevant information found in the documents."
        
        # Combine context chunks
        context_text = "\n\n".join([f"Document {i+1}: {doc}" for i, (doc, score) in enumerate(context)])
        
        prompt = f"""Human: Based ONLY on the following retrieved documents, provide a direct, concise answer to the question. If the information is found, state the answer clearly. If not found, say "Information not found in documents."

Retrieved Documents:
{context_text}

Question: {question}

Provide only the factual answer without introductory phrases:

Assistant: """
        
        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 500,
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}]
                })
            )
            response_body = json.loads(response['body'].read())
            return response_body['content'][0]['text'].strip()
        except Exception as e:
            print(f"Error generating with AWS: {e}")
            return f"Error: {str(e)}"