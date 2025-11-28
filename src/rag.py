import argparse
import os
import sys
from typing import List, Tuple  # ADDED Tuple import
import pandas as pd

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from retrievers.aws_retriever import AWSRetriever
    from retrievers.local_retriever import LocalRetriever
    from generators.aws_generator import AWSGenerator
    from generators.local_generator import LocalGenerator
    from generators.no_retrieval_generator import NoRetrievalGenerator
except ImportError as e:
    print(f"Import error: {e}")
    print("Some components may not be available. Creating fallback classes...")
    
    # Create fallback classes if imports fail
    class FallbackRetriever:
        def retrieve(self, query: str, k: int = 5):
            return [("No documents available for retrieval.", 1.0)]
    
    class FallbackGenerator:
        def generate(self, question: str, context = None):
            return f"Fallback answer for: {question}"
    
    AWSRetriever = FallbackRetriever
    LocalRetriever = FallbackRetriever
    AWSGenerator = FallbackGenerator
    LocalGenerator = FallbackGenerator
    NoRetrievalGenerator = FallbackGenerator

class RAGPipeline:
    def __init__(self, retriever_type: str, generator_type: str):
        self.retriever_type = retriever_type
        self.generator_type = generator_type
        
        # Get project root directory
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_dir = os.path.join(project_root, "data")
        
        # Create indices directory if it doesn't exist
        indices_dir = os.path.join(data_dir, "indices")
        os.makedirs(indices_dir, exist_ok=True)
        
        # Initialize retriever
        if retriever_type == "None":
            self.retriever = None
        elif retriever_type == "aws":
            self.retriever = AWSRetriever(
                corpus_path=os.path.join(data_dir, "corpus"),
                index_path=indices_dir
            )
        elif retriever_type == "local":
            self.retriever = LocalRetriever(
                corpus_path=os.path.join(data_dir, "corpus"),
                index_path=indices_dir
            )
        else:
            raise ValueError(f"Unknown retriever type: {retriever_type}")
        
        # Initialize generator
        if generator_type == "aws":
            self.generator = AWSGenerator()
        elif generator_type == "local":
            self.generator = LocalGenerator()
        else:
            raise ValueError(f"Unknown generator type: {generator_type}")
        
        # For no-retrieval system
        if retriever_type == "None":
            self.generator = NoRetrievalGenerator(generator_type)
    
    def answer_question(self, question: str) -> str:
        """Answer a single question"""
        if self.retriever_type == "None":
            # No retrieval - use generator directly
            return self.generator.generate(question)
        else:
            # RAG pipeline: retrieve then generate
            context = self.retriever.retrieve(question, k=5)
            return self.generator.generate(question, context)

def main():
    parser = argparse.ArgumentParser(description='RAG Pipeline for Ebola Outbreak QA')
    parser.add_argument('--retriever', type=str, required=True, 
                       choices=['aws', 'local', 'None'],
                       help='Type of retriever to use')
    parser.add_argument('--generator', type=str, required=True,
                       choices=['aws', 'local'],
                       help='Type of generator to use')
    
    args = parser.parse_args()
    
    # Get project root directory
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(project_root, "output")
    data_dir = os.path.join(project_root, "data")
    
    # Create output directory if needed
    os.makedirs(os.path.join(output_dir, "prediction"), exist_ok=True)
    
    # Check if corpus directory exists
    corpus_dir = os.path.join(data_dir, "corpus")
    if not os.path.exists(corpus_dir):
        print(f"Warning: Corpus directory {corpus_dir} does not exist")
        print("Creating empty corpus directory. Please add your evidence documents.")
        os.makedirs(corpus_dir, exist_ok=True)
    
    # Load questions using absolute path
    question_path = os.path.join(data_dir, "question.tsv")
    try:
        # Read the TSV file - it has header: question_id, question, question_type
        questions_df = pd.read_csv(question_path, sep="\t")
        
        # Check if we have the expected columns
        if 'question' in questions_df.columns:
            questions = questions_df['question'].tolist()
            print(f"Loaded {len(questions)} questions from 'question' column")
        else:
            # Fallback: if column names are different, use second column
            questions = questions_df.iloc[:, 1].tolist()
            print(f"Loaded {len(questions)} questions from second column")
        
        print(f"Sample questions: {questions[:3]}")
        
    except Exception as e:
        print(f"Error loading questions from {question_path}: {e}")
        # Create sample questions for testing
        questions = [
            "When did the 2014-2016 Ebola outbreak start?",
            "Which countries were most affected by the Ebola outbreak?",
            "How many cases were reported in the Ebola outbreak?",
            "What was the international response to the Ebola outbreak?",
            "When was the Ebola outbreak declared over?"
        ]
        print(f"Using sample questions: {questions}")
    
    # Initialize pipeline
    rag_pipeline = RAGPipeline(args.retriever, args.generator)
    
    # Generate answers
    predictions = []
    for i, question in enumerate(questions):
        print(f"Processing question {i+1}/{len(questions)}: {question}")
        try:
            answer = rag_pipeline.answer_question(question)
            predictions.append(answer)
            print(f"Answer: {answer}\n")
        except Exception as e:
            error_msg = f"Error processing question: {str(e)}"
            print(f"ERROR: {error_msg}")
            predictions.append(error_msg)
    
    # Save predictions using absolute path
    output_file = os.path.join(output_dir, "prediction", f"{args.retriever}.{args.generator}.tsv")
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, pred in enumerate(predictions):
            # Format as Q001: answer, Q002: answer, etc.
            question_id = f"Q{str(i+1).zfill(3)}"
            f.write(f"{question_id}: {pred}\n")
    
    print(f"Predictions saved to {output_file}")
    
    print(f"Predictions saved to {output_file}")

if __name__ == "__main__":
    main()