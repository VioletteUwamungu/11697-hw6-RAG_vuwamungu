# src/generators/api_generator.py
from .base_generator import BaseGenerator
import openai
import os

class APIGenerator(BaseGenerator):
    def __init__(self):
        self.client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    
    def generate(self, question: str, context: str = "") -> str:
        prompt = self._build_prompt(question, context)
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",  # or gpt-4 if you have access
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0.1
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Error: {str(e)}"