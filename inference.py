import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import io
import json

# Global variables to avoid reloading the model multiple times
MODEL = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_MAPPING = None

def model_fn(model_dir):
    """Load the model only once and keep it in memory for faster inference."""
    global MODEL, CLASS_MAPPING

    if MODEL is not None:
        print("Model already loaded, reusing the existing model.")
        return {'model': MODEL, 'device': DEVICE, 'class_mapping': CLASS_MAPPING}

    print("Loading model for the first time...")

    try:
        # Check available files
        print(f"Files in model_dir: {os.listdir(model_dir)}")
        
        # Initialize model architecture
        model = models.resnet50(pretrained=False)
        
        # Load model weights
        model_path = os.path.join(model_dir, 'model.pth')
        if not os.path.exists(model_path):
            model_path = os.path.join(model_dir, 'best_model.pth')
        
        print(f"Loading model from: {model_path}")
        state_dict = torch.load(model_path, map_location=DEVICE)
        
        # Handle different state dict formats
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        
        # Load class mapping
        mapping_file = os.path.join(model_dir, 'class_mapping.json')
        with open(mapping_file, 'r') as f:
            CLASS_MAPPING = json.load(f)
        
        # Modify final layer to match number of classes
        num_classes = len(CLASS_MAPPING)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.load_state_dict(state_dict)

        model.to(DEVICE)
        model.eval()

        MODEL = model  # Cache the model globally

        print("Model loaded successfully")
        return {'model': MODEL, 'device': DEVICE, 'class_mapping': CLASS_MAPPING}

    except Exception as e:
        print(f"Error loading model: {str(e)}")
        raise

def input_fn(request_body, content_type):
    """Preprocess input image."""
    print(f"Received content_type: {content_type}")

    try:
        if content_type == 'application/x-image':
            image = Image.open(io.BytesIO(request_body)).convert('RGB')
        else:
            raise ValueError(f"Unsupported content type: {content_type}")

        # Apply transformations
        transform = transforms.Compose([
            transforms.Resize((224, 224)),  # Resize before conversion
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
        return image_tensor

    except Exception as e:
        print(f"Error in input processing: {str(e)}")
        raise

def predict_fn(input_data, model_dict):
    """Run inference on preprocessed data."""
    print("Starting prediction...")
    
    try:
        model = model_dict['model']
        device = model_dict['device']
        class_mapping = model_dict['class_mapping']

        input_data = input_data.to(device)

        with torch.no_grad():
            output = model(input_data)
            probabilities = torch.nn.functional.softmax(output, dim=1)

        probs, indices = torch.topk(probabilities[0], len(class_mapping))

        predictions = [
            {'disease': [k for k, v in class_mapping.items() if v == idx.item()][0], 
             'probability': float(prob.item())}
            for idx, prob in zip(indices, probs)
        ]

        print(f"Predictions: {predictions}")
        return predictions

    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        raise

def output_fn(predictions, accept):
    """Post-process the predictions into JSON output."""
    print(f"Processing output with accept type: {accept}")

    try:
        if accept == 'application/json':
            return json.dumps(predictions)
        raise ValueError(f"Unsupported accept type: {accept}")

    except Exception as e:
        print(f"Error in output processing: {str(e)}")
        raise
