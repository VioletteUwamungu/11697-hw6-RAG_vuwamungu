# check_models.py
import boto3
import json

def check_available_models():
    bedrock = boto3.client('bedrock', region_name='us-east-1')
    response = bedrock.list_foundation_models()
    
    print("Available Claude models:")
    for model in response['modelSummaries']:
        if 'claude' in model['modelId'].lower():
            print(f"  - {model['modelId']} ({model['modelName']})")

check_available_models()