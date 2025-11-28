# src/generators/open_generator.py
from .base_generator import BaseGenerator
import requests
import json

class OpenGenerator(BaseGenerator):
    def __init__(self):
        # Using Hugging Face inference API as an example
        # You can replace with local model if preferred
        self.api_url = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-large"
        self.headers = {"Authorization": f"Bearer {os.getenv('HF_API_KEY')}"}
    
    def generate(self, question: str, context: str = "") -> str:
        prompt = self._build_prompt(question, context)
        
        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json={"inputs": prompt, "parameters": {"max_length": 150}}
            )
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0]['generated_text'].replace(prompt, '').strip()
            else:
                return "No response generated"
        except Exception as e:
            return f"Error: {str(e)}"