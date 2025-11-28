import argparse
import pandas as pd
import boto3
import re
import numpy as np
import os
import json

def calculate_f1_score(predictions, ground_truths):
    """Calculate token-level F1 score between predictions and ground truths"""
    f1_scores = []
    
    for pred, truth in zip(predictions, ground_truths):
        # Tokenize by splitting on non-alphanumeric characters
        pred_tokens = set(re.findall(r'\w+', pred.lower()))
        truth_tokens = set(re.findall(r'\w+', truth.lower()))
        
        # Calculate precision, recall, F1
        if not pred_tokens and not truth_tokens:
            f1_scores.append(1.0)
            continue
            
        common_tokens = pred_tokens.intersection(truth_tokens)
        precision = len(common_tokens) / len(pred_tokens) if pred_tokens else 0
        recall = len(common_tokens) / len(truth_tokens) if truth_tokens else 0
        
        if precision + recall == 0:
            f1_scores.append(0.0)
        else:
            f1 = 2 * (precision * recall) / (precision + recall)
            f1_scores.append(f1)
    
    return np.mean(f1_scores), f1_scores

def llm_judge_evaluation_bedrock(questions, predictions, ground_truths, bedrock_runtime):
    """Use Claude via AWS Bedrock to evaluate answer quality on scale 1-5"""
    scores = []
    
    # Use the ACTIVE models from your account
    active_models = [
        'anthropic.claude-3-7-sonnet-20250219-v1:0',  # Claude 3.7 Sonnet - newest and best
        'anthropic.claude-3-5-haiku-20241022-v1:0',   # Claude 3.5 Haiku - fast and cheap
        'anthropic.claude-3-haiku-20240307-v1:0',     # Claude 3 Haiku - reliable
    ]
    
    working_model = None
    # Test which model works first
    for model_id in active_models:
        try:
            print(f"Testing model: {model_id}")
            # For newer Claude models, we need to use the messages API
            test_body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 5,
                "messages": [{"role": "user", "content": "Test"}]
            })
            response = bedrock_runtime.invoke_model(modelId=model_id, body=test_body)
            working_model = model_id
            print(f"✓ Success! Using model: {working_model}")
            break
        except Exception as e:
            print(f"✗ Failed with {model_id}: {e}")
            continue
    
    if not working_model:
        print("ERROR: No working Claude model found!")
        return 1.0, [1] * len(questions)
    
    successful_judgments = 0
    for i, (question, pred, truth) in enumerate(zip(questions, predictions, ground_truths)):
        try:
            # Use the messages API format for newer Claude models
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 10,
                "temperature": 0,
                "messages": [{
                    "role": "user", 
                    "content": f"""You are evaluating a QA system's answers about the Ebola virus outbreak.

Question: {question}

Ground Truth Answer: {truth}

System's Generated Answer: {pred}

Evaluate the Generated Answer based on factual correctness and completeness compared to the Ground Truth.

Output ONLY a single integer score from 1 to 5 using this scale:
5 - Perfect: Fully correct, complete, and matches all key information
4 - Very Good: Mostly correct, minor omissions but key facts present  
3 - Partial: Some correct information but missing important details or has minor errors
2 - Poor: Mostly incorrect but shows some relevant understanding
1 - Very Poor: Completely incorrect or irrelevant

ONLY output the number, no other text."""
                }]
            })
            
            response = bedrock_runtime.invoke_model(
                modelId=working_model,
                body=body
            )
            
            response_body = json.loads(response['body'].read())
            score_text = response_body['content'][0]['text'].strip()
            
            # Extract the first number found
            numbers = re.findall(r'\d+', score_text)
            if numbers:
                score = int(numbers[0])
                scores.append(min(max(score, 1), 5))  # Ensure score is between 1-5
                print(f"Q{i+1}: Score {score}")
                successful_judgments += 1
            else:
                print(f"Q{i+1}: No score found, defaulting to 1. Response: {score_text}")
                scores.append(1)
            
        except Exception as e:
            print(f"Error judging Q{i+1}: {e}")
            scores.append(1)  # Default low score on error
    
    print(f"Successfully judged {successful_judgments}/{len(questions)} questions")
    return np.mean(scores), scores

def main():
    parser = argparse.ArgumentParser(description='Evaluate QA system predictions using AWS Bedrock')
    parser.add_argument('--prediction_file', required=True, help='Path to prediction TSV file')
    parser.add_argument('--output_dir', default='output/evaluation', help='Output directory for results')
    parser.add_argument('--region', default='us-east-1', help='AWS region for Bedrock')
    
    args = parser.parse_args()
    
    # DEBUG: Check current directory and file existence
    print("Current working directory:", os.getcwd())
    print("Files in data directory:", os.listdir('data') if os.path.exists('data') else "Data dir not found")
    
    # Initialize Bedrock client
    try:
        bedrock_runtime = boto3.client('bedrock-runtime', region_name=args.region)
        print("AWS Bedrock client initialized successfully")
    except Exception as e:
        print(f"Error initializing Bedrock client: {e}")
        return
    
    # Load predictions
    print(f"Loading predictions from: {args.prediction_file}")
    predictions_df = pd.read_csv(args.prediction_file, sep='\t', header=None, names=['prediction'])
    print(f"Loaded {len(predictions_df)} predictions")
    
    # Load ground truth with absolute paths and error checking
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Project root
    questions_path = os.path.join(base_dir, 'data', 'question.tsv')
    answers_path = os.path.join(base_dir, 'data', 'answer.tsv')
    
    print(f"Looking for questions at: {questions_path}")
    print(f"Looking for answers at: {answers_path}")
    print(f"Questions file exists: {os.path.exists(questions_path)}")
    print(f"Answers file exists: {os.path.exists(answers_path)}")
    
    if not os.path.exists(questions_path) or not os.path.exists(answers_path):
        print("ERROR: Ground truth files not found!")
        return
    
    # Load ground truth with headers
    try:
        questions_df = pd.read_csv(questions_path, sep='\t', header=0)  # header=0 means first row is header
        answers_df = pd.read_csv(answers_path, sep='\t', header=0)      # header=0 means first row is header
        print(f"Loaded {len(questions_df)} questions and {len(answers_df)} answers")
        
        # Debug: Check column names
        print(f"Questions columns: {questions_df.columns.tolist()}")
        print(f"Answers columns: {answers_df.columns.tolist()}")
        
    except Exception as e:
        print(f"Error loading ground truth files: {e}")
        return

    # Merge questions and answers on question_id
    ground_truth_df = pd.merge(questions_df, answers_df, on='question_id')
    print(f"Merged ground truth: {len(ground_truth_df)} QA pairs")

    # Debug: Show first few merged rows
    print("First 3 merged QA pairs:")
    print(ground_truth_df[['question_id', 'question', 'answer']].head(3))
    
    # Ensure alignment
    if len(predictions_df) != len(ground_truth_df):
        print(f"Warning: Prediction count ({len(predictions_df)}) doesn't match ground truth ({len(ground_truth_df)})")
        min_len = min(len(predictions_df), len(ground_truth_df))
        predictions = predictions_df['prediction'].tolist()[:min_len]
        questions = ground_truth_df['question'].tolist()[:min_len]
        ground_truths = ground_truth_df['answer'].tolist()[:min_len]
        print(f"Using first {min_len} pairs for evaluation")
    else:
        predictions = predictions_df['prediction'].tolist()
        questions = ground_truth_df['question'].tolist()
        ground_truths = ground_truth_df['answer'].tolist()
    
    # Calculate F1 scores
    avg_f1, individual_f1 = calculate_f1_score(predictions, ground_truths)
    print(f"Average F1 Score: {avg_f1:.4f}")
    
    # LLM-as-a-judge evaluation using Bedrock
    print("Starting LLM evaluation with AWS Bedrock...")
    avg_llm_score, individual_llm_scores = llm_judge_evaluation_bedrock(questions, predictions, ground_truths, bedrock_runtime)
    print(f"Average LLM Score: {avg_llm_score:.4f}")
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save results
    input_filename = os.path.basename(args.prediction_file)
    output_filename = input_filename.replace('.tsv', '_eval.tsv')
    output_path = os.path.join(args.output_dir, output_filename)
    
    with open(output_path, 'w') as f:
        f.write(f"{avg_llm_score:.4f}\t{avg_f1:.4f}\n")
    
    # Save detailed results
    detailed_filename = input_filename.replace('.tsv', '_detailed.csv')
    detailed_path = os.path.join(args.output_dir, detailed_filename)
    
    detailed_df = pd.DataFrame({
        'question': questions,
        'ground_truth': ground_truths,
        'prediction': predictions,
        'llm_score': individual_llm_scores,
        'f1_score': individual_f1
    })
    detailed_df.to_csv(detailed_path, index=False)
    
    print(f"Results saved to: {output_path}")
    print(f"Detailed results saved to: {detailed_path}")
    print(f"Final Scores - LLM: {avg_llm_score:.4f}, F1: {avg_f1:.4f}")

if __name__ == "__main__":
    main()