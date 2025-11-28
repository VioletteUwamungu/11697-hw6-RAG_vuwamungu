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
        prompt = f"""Human: Answer the following question based on your general knowledge. If you don't know the specific answer, provide a general response.

Question: {question}

Please provide a helpful response.

Assistant: """
        
        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 500,
                    "temperature": 0.3,
                    "messages": [{"role": "user", "content": prompt}]
                })
            )
            response_body = json.loads(response['body'].read())
            return response_body['content'][0]['text']
        except Exception as e:
            print(f"AWS Bedrock error: {e}")
            return f"I cannot answer this question without access to specific information."
    
    def _generate_local(self, question: str) -> str:
        return f"I cannot answer '{question}' without retrieval from specific documents."
    
    def generate(self, question: str, context: List[Tuple[str, float]] = None) -> str:
        """Generate answer without retrieval"""
        if self.model_type == "aws":
            return self._generate_aws(question)
        else:
            return self._generate_local(question)