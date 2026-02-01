# build_database.py - FIXED VERSION
import os
import numpy as np
import pickle
import cv2
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import faiss

def extract_color_histogram(img_path, bins=8):
    """Extract color histogram features"""
    try:
        img = cv2.imread(img_path)
        if img is None:
            return np.zeros(bins * 3)  # 3 channels
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (200, 200))  # Standardize size
        
        # Calculate histogram for each channel
        hist_r = cv2.calcHist([img], [0], None, [bins], [0, 256]).flatten()
        hist_g = cv2.calcHist([img], [1], None, [bins], [0, 256]).flatten()
        hist_b = cv2.calcHist([img], [2], None, [bins], [0, 256]).flatten()
        
        # Combine
        hist = np.concatenate([hist_r, hist_g, hist_b])
        hist = hist / (hist.sum() + 1e-7)  # Normalize
        
        return hist
    except:
        return np.zeros(bins * 3)

def build_database():
    print("🔨 Building database with correct features...")
    
    # Collect all images
    all_images = []
    all_features = []
    
    # Process catalog images
    if os.path.exists('ring_catalog'):
        print("Processing catalog images...")
        for img_file in os.listdir('ring_catalog'):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join('ring_catalog', img_file)
                features = extract_color_histogram(img_path)
                all_images.append(img_path)
                all_features.append(features)
    
    # Process augmented images
    if os.path.exists('ring_augmented'):
        print("Processing augmented images...")
        aug_files = os.listdir('ring_augmented')
        # Use all augmented images or sample
        for img_file in aug_files:  # Use ALL 1947 images
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join('ring_augmented', img_file)
                features = extract_color_histogram(img_path)
                all_images.append(img_path)
                all_features.append(features)
    
    if not all_images:
        print("❌ No images found!")
        return False
    
    all_features = np.array(all_features)
    print(f"✅ Extracted features from {len(all_images)} images")
    print(f"   Feature shape: {all_features.shape}")
    
    # Create scaler
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(all_features)
    
    # PCA - FIX: n_components must be <= min(n_samples, n_features)
    n_samples, n_features = all_features.shape
    n_components = min(20, n_samples - 1, n_features)  # Max 20 components
    
    pca = PCA(n_components=n_components)
    features_pca = pca.fit_transform(features_scaled)
    
    print(f"   PCA components: {n_components}")
    
    # Create FAISS index
    dimension = features_pca.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(features_pca.astype('float32'))
    
    # Save database
    data = {
        'scaler': scaler,
        'pca': pca,
        'index': faiss.serialize_index(index),
        'image_paths': all_images,
        'features': all_features,
        'feature_dimension': all_features.shape[1]
    }
    
    with open('ring_database_correct.pkl', 'wb') as f:
        pickle.dump(data, f)
    
    print(f"✅ Database saved: {len(all_images)} images")
    print(f"   Original catalog: 177 images")
    print(f"   Augmented images: {len(all_images) - 177} images")
    print(f"   Total: {len(all_images)} images")
    return True

if __name__ == "__main__":
    build_database()