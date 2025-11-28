import subprocess
import sys
import os

def run_system(retriever, generator):
    """Run a single RAG system configuration"""
    print(f"\n{'='*60}")
    print(f"Running: retriever={retriever}, generator={generator}")
    print(f"{'='*60}")
    
    try:
        # Run from the src directory
        result = subprocess.run([
            sys.executable, "rag.py", 
            "--retriever", retriever,
            "--generator", generator
        ], check=True, cwd=os.path.dirname(__file__))
        print("SUCCESS")
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR: {e}")
        return False

def main():
    # Test all required combinations
    systems = [
        ("None", "aws"),      # No-retrieval with AWS
        ("None", "local"),    # No-retrieval with local
        ("aws", "aws"),       # AWS retriever + AWS generator
        ("aws", "local"),     # AWS retriever + local generator  
        ("local", "aws"),     # Local retriever + AWS generator
        ("local", "local")    # Local retriever + local generator
    ]
    
    success_count = 0
    for retriever, generator in systems:
        if run_system(retriever, generator):
            success_count += 1
    
    print(f"\n{'='*60}")
    print(f"Completed: {success_count}/{len(systems)} systems successful")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()