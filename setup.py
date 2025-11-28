# setup.py
import os
from dotenv import load_dotenv

def setup_environment():
    """Create .env file template if it doesn't exist"""
    if not os.path.exists('.env'):
        with open('.env', 'w') as f:
            f.write("""# API Keys
OPENAI_API_KEY=your_openai_api_key_here
HF_API_KEY=your_huggingface_api_key_here

# Configuration
CORPUS_DIR=data/corpus
OUTPUT_DIR=output
""")
        print("Created .env template. Please fill in your actual API keys.")
        print("Remember to add .env to .gitignore to keep your keys secure!")
    else:
        print(".env file already exists.")
    
    # Create output directory placeholders
    os.makedirs('output/prediction', exist_ok=True)
    os.makedirs('output/evaluation', exist_ok=True)
    
    # Create .gitkeep files if they don't exist
    with open('output/prediction/.gitkeep', 'w') as f:
        pass
    with open('output/evaluation/.gitkeep', 'w') as f:
        pass

if __name__ == "__main__":
    setup_environment()