# 3. Create a utility script: utils.py

import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import euclidean
import json

def visualize_preprocessing_steps(image_path):
    """Visualize each step of the preprocessing pipeline"""
    from visual_search_system import RingPreprocessor
    
    preprocessor = RingPreprocessor()
    
    # Load original image
    original = Image.open(image_path).convert('RGB')
    
    # Apply each step individually
    steps = []
    step_names = []
    
    # Step 1: Remove background
    img = preprocessor.remove_background(original)
    steps.append(img)
    step_names.append("Background Removal")
    
    # Step 2: Align
    img = preprocessor.align_image(img)
    steps.append(img)
    step_names.append("Alignment")
    
    # Step 3: Remove gemstones
    img = preprocessor.remove_gemstone_effects(img)
    steps.append(img)
    step_names.append("Gemstone Removal")
    
    # Step 4: Denoise
    img = preprocessor.denoise_image(img)
    steps.append(img)
    step_names.append("Denoising")
    
    # Step 5: Enhance contrast
    img = preprocessor.enhance_contrast(img)
    steps.append(img)
    step_names.append("Contrast Enhancement")
    
    # Step 6: Normalize
    img = preprocessor.normalize_pixels(img)
    steps.append(img)
    step_names.append("Normalization")
    
    # Step 7: Enhance resolution
    img = preprocessor.enhance_resolution(img)
    steps.append(img)
    step_names.append("Resolution Enhancement")
    
    # Create visualization
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    # Original image
    axes[0].imshow(original)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    # Preprocessing steps
    for i, (step_img, step_name) in enumerate(zip(steps, step_names), 1):
        axes[i].imshow(step_img)
        axes[i].set_title(f"Step {i}: {step_name}")
        axes[i].axis('off')
    
    # Remove unused subplots
    for i in range(len(steps) + 1, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return steps

def evaluate_search_performance(database, test_images_dir, num_tests=50):
    """Evaluate the search system performance"""
    import random
    from visual_search_system import RingPreprocessor
    
    preprocessor = RingPreprocessor()
    
    # Get list of test images
    test_images = []
    for img_file in os.listdir(test_images_dir):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            test_images.append(os.path.join(test_images_dir, img_file))
    
    if len(test_images) < num_tests:
        num_tests = len(test_images)
    
    # Select random test images
    test_images = random.sample(test_images, num_tests)
    
    metrics = {
        'top1_accuracy': 0,
        'top3_accuracy': 0,
        'top5_accuracy': 0,
        'avg_precision': [],
        'avg_recall': [],
        'avg_similarity_scores': []
    }
    
    for test_img_path in test_images:
        # Extract original ring ID from filename
        original_id = os.path.basename(test_img_path).split('_')[0]
        
        # Search for similar rings
        results = database.search_similar(test_img_path, top_k=10)
        
        # Check if original is in results
        result_ids = [r['image_name'].split('_')[0] for r in results]
        
        # Calculate metrics
        if original_id in result_ids[:1]:
            metrics['top1_accuracy'] += 1
        if original_id in result_ids[:3]:
            metrics['top3_accuracy'] += 1
        if original_id in result_ids[:5]:
            metrics['top5_accuracy'] += 1
        
        # Calculate precision/recall
        relevant = 1  # Only the original is relevant
        retrieved_relevant = result_ids[:5].count(original_id)
        
        precision = retrieved_relevant / 5
        recall = retrieved_relevant / relevant
        
        metrics['avg_precision'].append(precision)
        metrics['avg_recall'].append(recall)
        
        # Get similarity scores
        for result in results[:5]:
            if result['image_name'].split('_')[0] == original_id:
                metrics['avg_similarity_scores'].append(result['similarity_score'])
                break
    
    # Calculate averages
    metrics['top1_accuracy'] = metrics['top1_accuracy'] / num_tests
    metrics['top3_accuracy'] = metrics['top3_accuracy'] / num_tests
    metrics['top5_accuracy'] = metrics['top5_accuracy'] / num_tests
    metrics['avg_precision'] = np.mean(metrics['avg_precision'])
    metrics['avg_recall'] = np.mean(metrics['avg_recall'])
    metrics['avg_similarity_scores'] = np.mean(metrics['avg_similarity_scores'])
    
    print("Performance Evaluation Results:")
    print(f"  Top-1 Accuracy: {metrics['top1_accuracy']:.2%}")
    print(f"  Top-3 Accuracy: {metrics['top3_accuracy']:.2%}")
    print(f"  Top-5 Accuracy: {metrics['top5_accuracy']:.2%}")
    print(f"  Average Precision: {metrics['avg_precision']:.2%}")
    print(f"  Average Recall: {metrics['avg_recall']:.2%}")
    print(f"  Average Similarity Score: {metrics['avg_similarity_scores']:.2f}")
    
    return metrics

def create_ring_catalog_json(catalog_path='ring_catalog', output_file='ring_catalog.json'):
    """Create a JSON catalog with ring metadata"""
    catalog = {}
    
    for img_file in os.listdir(catalog_path):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            ring_id = os.path.splitext(img_file)[0]
            
            # Extract information from filename (if structured)
            parts = ring_id.split('_')
            
            catalog[ring_id] = {
                'filename': img_file,
                'path': os.path.join(catalog_path, img_file),
                'type': 'ring',
                'attributes': {
                    'material': 'unknown',
                    'style': 'unknown',
                    'gemstones': 'unknown',
                    'price_range': 'unknown'
                }
            }
    
    # Save to JSON
    with open(output_file, 'w') as f:
        json.dump(catalog, f, indent=2)
    
    print(f"Catalog saved to {output_file}")
    print(f"Total rings: {len(catalog)}")
    
    return catalog

def batch_process_images(input_dir, output_dir):
    """Batch process images for the catalog"""
    from visual_search_system import RingPreprocessor
    
    os.makedirs(output_dir, exist_ok=True)
    preprocessor = RingPreprocessor()
    
    processed_count = 0
    
    for img_file in os.listdir(input_dir):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            try:
                img_path = os.path.join(input_dir, img_file)
                
                # Preprocess image
                processed = preprocessor.preprocess_pipeline(img_path)
                
                # Save processed image
                output_path = os.path.join(output_dir, f"processed_{img_file}")
                processed.save(output_path, 'JPEG', quality=95)
                
                processed_count += 1
                
                if processed_count % 10 == 0:
                    print(f"Processed {processed_count} images...")
                    
            except Exception as e:
                print(f"Error processing {img_file}: {e}")
    
    print(f"Batch processing complete! Processed {processed_count} images.")
    return processed_count

if __name__ == "__main__":
    # Example usage
    print("Utility functions loaded.")
    print("\nAvailable functions:")
    print("1. visualize_preprocessing_steps(image_path)")
    print("2. evaluate_search_performance(database, test_images_dir)")
    print("3. create_ring_catalog_json(catalog_path)")
    print("4. batch_process_images(input_dir, output_dir)")