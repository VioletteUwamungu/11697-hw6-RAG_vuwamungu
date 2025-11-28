import boto3
import json
from typing import List, Tuple

class NoRetrievalGenerator:
    def __init__(self, model_type: str = "aws"):
        self.model_type = model_type
        if model_type == "aws":
            self.bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')
            self.model_id = 'anthropic.claude-3-haiku-20240307-v1:0'
    
    def _generate_aws(self, question: str) -> str:
        prompt = f"""Human: Provide a direct, concise answer to the question. If you don't know, say "I don't know."

Question: {question}

Answer only with the factual information:

Assistant: """
        
        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 300,
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}]
                })
            )
            response_body = json.loads(response['body'].read())
            return response_body['content'][0]['text'].strip()
        except Exception as e:
            print(f"AWS Bedrock error: {e}")
            return "I don't know."
    
    def _generate_local(self, question: str) -> str:
        return "I don't know."
    
    def generate(self, question: str, context: List[Tuple[str, float]] = None) -> str:
        """Generate answer without retrieval"""
        if self.model_type == "aws":
            return self._generate_aws(question)
        else:
            return self._generate_local(question)