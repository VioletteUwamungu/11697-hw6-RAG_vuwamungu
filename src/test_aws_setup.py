import boto3
import json

def test_bedrock_models():
    """Test which Bedrock models are available"""
    try:
        bedrock = boto3.client('bedrock', region_name='us-east-1')
        models = bedrock.list_foundation_models()
        
        print("Available Bedrock models:")
        print("-" * 50)
        for model in models['modelSummaries']:
            if 'claude' in model['modelId'].lower():
                print(f"✓ {model['modelId']}")
            else:
                print(f"  {model['modelId']}")
        
        return True
    except Exception as e:
        print(f"Error accessing Bedrock: {e}")
        return False

def test_bedrock_runtime():
    """Test if we can invoke a model"""
    try:
        bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')
        
        # Try Claude models
        test_models = [
            'anthropic.claude-3-haiku-20240307-v1:0',
            'anthropic.claude-3-sonnet-20240229.v1:0',
            'anthropic.claude-v2:1',
            'anthropic.claude-v2'
        ]
        
        for model_id in test_models:
            try:
                print(f"Testing {model_id}...")
                response = bedrock_runtime.invoke_model(
                    modelId=model_id,
                    body=json.dumps({
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": 100,
                        "messages": [{"role": "user", "content": "Hello, are you working?"}]
                    })
                )
                response_body = json.loads(response['body'].read())
                print(f"✓ {model_id} - SUCCESS")
                print(f"Response: {response_body['content'][0]['text']}")
                return model_id
            except Exception as e:
                print(f"✗ {model_id} - FAILED: {e}")
        
        return None
    except Exception as e:
        print(f"Bedrock runtime error: {e}")
        return None

if __name__ == "__main__":
    print("Testing AWS Bedrock setup...")
    test_bedrock_models()
    print("\nTesting model invocation...")
    working_model = test_bedrock_runtime()
    
    if working_model:
        print(f"\n✅ Use this model ID: {working_model}")
    else:
        print("\n❌ No working models found. Using fallback responses.")