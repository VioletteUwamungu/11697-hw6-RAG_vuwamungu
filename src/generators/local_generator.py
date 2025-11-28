from typing import List, Tuple

class LocalGenerator:
    def __init__(self):
        pass
    
    def generate(self, question: str, context: List[Tuple[str, float]]) -> str:
        """Generate answer using retrieved context"""
        if not context:
            return "No relevant documents found to answer this question."
        
        # Simple approach: return the most relevant document chunk
        if context:
            best_chunk, best_score = context[0]
            return f"Based on the most relevant document (score: {best_score:.3f}): {best_chunk[:500]}..."
        
        return "Could not generate answer from retrieved documents."