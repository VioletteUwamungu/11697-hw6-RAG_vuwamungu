# run_evaluations.py
import subprocess
import sys
import os

def run_all_evaluations():
    prediction_files = [
        "output/prediction/aws.aws.tsv",
        "output/prediction/aws.local.tsv",
        "output/prediction/local.aws.tsv",
        "output/prediction/local.local.tsv", 
        "output/prediction/None.aws.tsv",
        "output/prediction/None.local.tsv"
    ]
    
    print("Starting evaluation of all 6 QA systems...")
    
    for file in prediction_files:
        if os.path.exists(file):
            print(f"\n{'='*50}")
            print(f"Evaluating: {file}")
            print(f"{'='*50}")
            
            try:
                subprocess.run([sys.executable, "src/evaluate.py", "--prediction_file", file], check=True)
            except subprocess.CalledProcessError as e:
                print(f"Error evaluating {file}: {e}")
        else:
            print(f"File not found: {file}")
    
    print(f"\n{'='*50}")
    print("All evaluations completed!")
    print(f"{'='*50}")

if __name__ == "__main__":
    run_all_evaluations()