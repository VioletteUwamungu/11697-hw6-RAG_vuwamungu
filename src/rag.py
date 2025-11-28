# src/rag.py
import argparse
import os
import pandas as pd
from typing import List, Dict, Any
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from retrievers.api_retriever import APIRetriever
from retrievers.open_retriever import OpenRetriever
from generators.api_generator import APIGenerator
from generators.open_generator import OpenGenerator

def load_questions(question_file: str) -> List[str]:
    """Load questions from TSV file"""
    df = pd.read_csv(question_file, sep='\t', header=None, names=['question', 'type'])
    return df['question'].tolist()

def main():
    parser = argparse.ArgumentParser(description='RAG Pipeline')
    parser.add_argument('--retriever', type=str, choices=['api', 'open', 'none'], required=True, 
                       help='Type of retriever: api, open, or none')
    parser.add_argument('--generator', type=str, choices=['api', 'open'], required=True,
                       help='Type of generator: api or open')
    parser.add_argument('--question_file', type=str, default='data/question.tsv',
                       help='Path to question TSV file')
    parser.add_argument('--corpus_dir', type=str, default='data/corpus',
                       help='Path to document corpus directory')
    parser.add_argument('--output_dir', type=str, default='output/prediction',
                       help='Output directory for predictions')
    
    args = parser.parse_args()
    
    # Load questions
    questions = load_questions(args.question_file)
    
    # Initialize retriever
    retriever = None
    if args.retriever != 'none':
        if args.retriever == 'api':
            retriever = APIRetriever(args.corpus_dir)
        else:  # open
            retriever = OpenRetriever(args.corpus_dir)
    
    # Initialize generator
    if args.generator == 'api':
        generator = APIGenerator()
    else:  # open
        generator = OpenGenerator()
    
    # Process each question
    predictions = []
    for question in questions:
        if retriever:
            # RAG mode: retrieve + generate
            relevant_docs = retriever.retrieve(question, top_k=3)
            context = "\n\n".join([doc['content'] for doc in relevant_docs])
            answer = generator.generate(question, context)
            predictions.append({
                'prediction': answer,
                'retrieved_docs': [doc['filename'] for doc in relevant_docs]
            })
        else:
            # No-retrieval mode: direct generation
            answer = generator.generate(question, "")
            predictions.append({
                'prediction': answer,
                'retrieved_docs': []
            })
    
    # Save predictions
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = f"{args.retriever if args.retriever != 'none' else 'None'}.{args.generator}.tsv"
    output_path = os.path.join(args.output_dir, output_file)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for pred in predictions:
            additional_info = f"Retrieved: {','.join(pred['retrieved_docs'])}" if pred['retrieved_docs'] else ""
            f.write(f"{pred['prediction']}\t{additional_info}\n")
    
    print(f"Predictions saved to {output_path}")

if __name__ == "__main__":
    main()