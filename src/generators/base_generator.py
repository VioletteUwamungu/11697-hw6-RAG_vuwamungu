# src/generators/base_generator.py
from abc import ABC, abstractmethod

class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, question: str, context: str = "") -> str:
        """Generate answer for question, optionally using context"""
        pass
    
    def _build_prompt(self, question: str, context: str = "") -> str:
        """Build prompt for the generator"""
        if context:
            return f"""Based on the following context, answer the question concisely.

Context: {context}

Question: {question}

Answer: """
        else:
            return f"""Answer the following question concisely.

Question: {question}

Answer: """