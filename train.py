import os
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader

def create_data_loaders(data_dir, batch_size, workers):
    # Print directory contents for debugging
    print(f"Data directory: {data_dir}")
    print("Contents of data directory:")
    print(os.listdir(data_dir))
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Look for Train and Test directories
    train_dir = os.path.join(data_dir, 'Train')  # Note the capital 'T'
    test_dir = os.path.join(data_dir, 'Test')    # Note the capital 'T'
    
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Training directory not found at {train_dir}")
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Test directory not found at {test_dir}")
    
    print(f"Train directory: {train_dir}")
    print(f"Test directory: {test_dir}")
    print("Contents of Train directory:")
    print(os.listdir(train_dir))
    
    # Load training data
    train_dataset = torchvision.datasets.ImageFolder(
        train_dir,
        transform=transform
    )
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=workers
    )
    
    # Load test data
    test_dataset = torchvision.datasets.ImageFolder(
        test_dir,
        transform=transform
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=workers
    )
    
    print(f"Number of training samples: {len(train_dataset)}")
    print(f"Number of test samples: {len(test_dataset)}")
    print(f"Classes found: {train_dataset.classes}")
    
    return train_loader, test_loader, train_dataset.classes

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    try:
        # Create data loaders
        train_loader, test_loader, classes = create_data_loaders(
            args.data_dir,
            args.batch_size,
            args.workers
        )
        
        print(f"Number of classes: {len(classes)}")
        print(f"Classes: {classes}")
        
        # Save class mapping
        class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        with open(os.path.join(args.model_dir, 'class_mapping.json'), 'w') as f:
            json.dump(class_to_idx, f)
        
        # Create model
        model = models.resnet50(pretrained=True)
        num_classes = len(classes)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model = model.to(device)
        
        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        
        # Train the model
        best_test_acc = 0.0
        
        for epoch in range(args.epochs):
            print(f'Epoch {epoch+1}/{args.epochs}')
            print('-' * 10)
            
            # Training phase
            model.train()
            running_loss = 0.0
            running_corrects = 0
            
            for inputs, labels in train_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            
            epoch_loss = running_loss / len(train_loader.dataset)
            epoch_acc = running_corrects.double() / len(train_loader.dataset)
            
            print(f'Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            # Testing phase
            model.eval()
            test_loss = 0.0
            test_corrects = 0
            
            with torch.no_grad():
                for inputs, labels in test_loader:
                    inputs = inputs.to(device)
                    labels = labels.to(device)
                    
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    test_loss += loss.item() * inputs.size(0)
                    test_corrects += torch.sum(preds == labels.data)
            
            test_loss = test_loss / len(test_loader.dataset)
            test_acc = test_corrects.double() / len(test_loader.dataset)
            
            print(f'Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}')
            
            # Save best model
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'accuracy': best_test_acc,
                }, os.path.join(args.model_dir, 'best_model.pth'))
        
        print(f'Best Test Accuracy: {best_test_acc:.4f}')
        
        # Save final model
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'classes': classes,
        }, os.path.join(args.model_dir, 'final_model.pth'))
        
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        raise e

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--data-dir', type=str, default=os.environ.get('SM_CHANNEL_TRAINING'))
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR'))
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--workers', type=int, default=4)
    
    args = parser.parse_args()
    train(args)
