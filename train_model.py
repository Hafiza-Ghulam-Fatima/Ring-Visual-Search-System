# 2. Create a training script: train_model.py

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import json
from tqdm import tqdm

class RingDataset(Dataset):
    """Dataset for ring images"""
    
    def __init__(self, image_paths, labels=None, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        if self.labels is not None:
            label = self.labels[idx]
            return image, label
        
        return image


class RingSiameseNetwork(nn.Module):
    """Siamese network for ring similarity learning"""
    
    def __init__(self, embedding_dim=128):
        super().__init__()
        
        # Base CNN
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            
            nn.Linear(256, embedding_dim)
        )
    
    def forward(self, x):
        return self.cnn(x)


class ContrastiveLoss(nn.Module):
    """Contrastive loss for siamese networks"""
    
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin
    
    def forward(self, output1, output2, label):
        # Euclidean distance
        euclidean_distance = nn.functional.pairwise_distance(output1, output2)
        
        # Contrastive loss
        loss_contrastive = torch.mean(
            (1 - label) * torch.pow(euclidean_distance, 2) +
            label * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        )
        
        return loss_contrastive


def prepare_dataset(catalog_path='ring_catalog', augmented_path='ring_augmented'):
    """Prepare dataset for training"""
    all_images = []
    labels = []
    
    # Process catalog images
    for i, img_file in enumerate(os.listdir(catalog_path)):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(catalog_path, img_file)
            all_images.append(img_path)
            labels.append(i)  # Each original image gets unique label
    
    # Process augmented images (use same label as their original)
    augmented_count = 0
    for img_file in os.listdir(augmented_path):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            # Extract original index from filename
            base_name = img_file.split('_')[0]
            try:
                if base_name.startswith('ring'):
                    idx = int(base_name[4:]) - 1  # Convert ring_001 -> 0
                    if 0 <= idx < len(os.listdir(catalog_path)):
                        img_path = os.path.join(augmented_path, img_file)
                        all_images.append(img_path)
                        labels.append(idx)
                        augmented_count += 1
            except:
                continue
    
    print(f"Total images: {len(all_images)}")
    print(f"Original: {len(os.listdir(catalog_path))}")
    print(f"Augmented: {augmented_count}")
    
    return all_images, labels


def create_siamese_pairs(images, labels, num_pairs=10000):
    """Create positive and negative pairs for siamese training"""
    pairs = []
    pair_labels = []
    
    n = len(images)
    label_to_indices = {}
    
    # Group indices by label
    for i, label in enumerate(labels):
        if label not in label_to_indices:
            label_to_indices[label] = []
        label_to_indices[label].append(i)
    
    # Create positive pairs (same label)
    for label, indices in label_to_indices.items():
        if len(indices) >= 2:
            for _ in range(min(100, len(indices) * (len(indices) - 1) // 2)):
                i, j = np.random.choice(indices, 2, replace=False)
                pairs.append((images[i], images[j]))
                pair_labels.append(0)  # 0 for similar
    
    # Create negative pairs (different labels)
    all_labels = list(label_to_indices.keys())
    for _ in range(len(pairs)):  # Same number of negative pairs
        label1, label2 = np.random.choice(all_labels, 2, replace=False)
        i = np.random.choice(label_to_indices[label1])
        j = np.random.choice(label_to_indices[label2])
        pairs.append((images[i], images[j]))
        pair_labels.append(1)  # 1 for dissimilar
    
    return pairs, pair_labels


def train_siamese_model():
    """Train the siamese network"""
    # Prepare data
    print("Preparing dataset...")
    all_images, labels = prepare_dataset()
    pairs, pair_labels = create_siamese_pairs(all_images, labels, num_pairs=5000)
    
    # Split data
    train_pairs, val_pairs, train_labels, val_labels = train_test_split(
        pairs, pair_labels, test_size=0.2, random_state=42
    )
    
    # Create datasets
    train_dataset = SiameseDataset(train_pairs, train_labels)
    val_dataset = SiameseDataset(val_pairs, val_labels)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RingSiameseNetwork().to(device)
    
    # Loss and optimizer
    criterion = ContrastiveLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    num_epochs = 20
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        
        for batch_idx, (img1, img2, label) in enumerate(tqdm(train_loader)):
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)
            
            optimizer.zero_grad()
            
            output1 = model(img1)
            output2 = model(img2)
            
            loss = criterion(output1, output2, label)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for img1, img2, label in val_loader:
                img1, img2, label = img1.to(device), img2.to(device), label.to(device)
                
                output1 = model(img1)
                output2 = model(img2)
                
                loss = criterion(output1, output2, label)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'models/best_siamese_model.pth')
            print("  Saved best model!")
    
    print("Training complete!")
    return model


class SiameseDataset(Dataset):
    """Dataset for siamese network pairs"""
    
    def __init__(self, pairs, labels, transform=None):
        self.pairs = pairs
        self.labels = labels
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        img1_path, img2_path = self.pairs[idx]
        
        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')
        
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        return img1, img2, label


if __name__ == "__main__":
    # Train the siamese model
    model = train_siamese_model()
    
    # Save the final model
    torch.save(model.state_dict(), 'models/final_siamese_model.pth')
    print("Model saved to models/final_siamese_model.pth")