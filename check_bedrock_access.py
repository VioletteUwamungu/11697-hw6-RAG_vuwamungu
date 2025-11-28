# check_bedrock_access.py
import boto3
import json

def check_bedrock_access():
    bedrock = boto3.client('bedrock', region_name='us-east-1')
    
    print("=== Checking Bedrock Model Access ===")
    
    # List foundation models
    response = bedrock.list_foundation_models()
    
    print("\nAvailable Claude models with their access status:")
    claude_models = []
    for model in response['modelSummaries']:
        if 'claude' in model['modelId'].lower():
            status = model.get('modelLifecycle', {}).get('status', 'UNKNOWN')
            output_modes = model.get('outputModalities', [])
            claude_models.append({
                'modelId': model['modelId'],
                'modelName': model['modelName'],
                'status': status,
                'outputModes': output_modes
            })
            print(f"  - {model['modelId']}")
            print(f"    Name: {model['modelName']}")
            print(f"    Status: {status}")
            print(f"    Output Modes: {output_modes}")
            print()
    
    return claude_models

if __name__ == "__main__":
    check_bedrock_access()