import os
from pathlib import Path
from PIL import Image
import argparse
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import cosine
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.applications.vgg16 import preprocess_input


def build_cnn_model():
    """
    Build VGG16 CNN model for feature extraction (without top classification layer).
    Returns a model that extracts deep features from images.
    """
    base_model = VGG16(weights='imagenet', include_top=False, pooling='avg')
    return base_model


def extract_cnn_features(img_path, model):
    """
    Extract deep features from an image using CNN.
    
    Args:
        img_path (str): Path to image
        model: Keras CNN model
    
    Returns:
        numpy array: Feature vector of shape (512,)
    """
    try:
        img = keras_image.load_img(img_path, target_size=(224, 224))
        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        features = model.predict(img_array, verbose=0)
        return features.flatten()
    except Exception as e:
        print(f"  ⚠ Failed to extract features from {Path(img_path).name}: {e}")
        return None


def cosine_similarity(features1, features2):
    """
    Calculate cosine similarity between two feature vectors.
    Returns value between 0 and 1 (1 = identical, 0 = completely different)
    """
    return 1 - cosine(features1, features2)


def detect_duplicate_images(image_dir, threshold=0.80):
    """
    Detects duplicate and near-duplicate images using CNN-based feature extraction.
    
    Args:
        image_dir (str): Path to directory containing images
        threshold (float): Similarity threshold (0-1). Higher = stricter matching.
                          0.85 = catches most duplicates including angle variations
                          0.90 = catches very similar images
                          0.95 = catches only near-identical images
    
    Returns:
        dict: Mapping of duplicate groups
    """
    
    image_dir = Path(image_dir)
    
    if not image_dir.exists():
        print(f"Error: Directory '{image_dir}' does not exist.")
        return {}
    
    # Supported image formats
    supported_formats = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff'}
    
    # Find all image files
    image_files = [
        f for f in image_dir.rglob('*')
        if f.is_file() and f.suffix.lower() in supported_formats
    ]
    
    if not image_files:
        print(f"No image files found in '{image_dir}'")
        return {}
    
    print(f"Found {len(image_files)} image files.")
    print("Loading CNN model (VGG16)...\n")
    
    # Load pre-trained CNN model
    model = build_cnn_model()
    
    # Extract features for all images
    image_features = {}
    failed_images = []
    
    print(f"Extracting CNN features from {len(image_files)} images...\n")
    
    for idx, img_path in enumerate(image_files, 1):
        features = extract_cnn_features(str(img_path), model)
        
        if features is not None:
            image_features[str(img_path)] = features
            print(f"  [{idx}/{len(image_files)}] Processed: {img_path.name}")
        else:
            failed_images.append(str(img_path))
        
        if idx % 10 == 0:
            print()
    
    if failed_images:
        print(f"\nWarning: {len(failed_images)} image(s) could not be processed.\n")
    
    if len(image_features) < 2:
        print("Not enough valid images to compare.")
        return {}
    
    # Find duplicates by comparing feature vectors
    duplicates = defaultdict(list)
    processed = set()
    
    feature_items = list(image_features.items())
    
    print(f"\nComparing {len(feature_items)} images (threshold: {threshold})...\n")
    
    for i, (img1_path, features1) in enumerate(feature_items):
        if img1_path in processed:
            continue
        
        duplicates[img1_path] = [img1_path]
        
        for img2_path, features2 in feature_items[i+1:]:
            if img2_path in processed:
                continue
            
            # Calculate cosine similarity between feature vectors
            similarity = cosine_similarity(features1, features2)
            
            if similarity >= threshold:
                duplicates[img1_path].append((img2_path, similarity))
                processed.add(img2_path)
    
    # Convert to sorted list and remove non-duplicate entries
    final_duplicates = {}
    for k, v in duplicates.items():
        if len(v) > 1:
            # Sort by similarity score
            v_sorted = sorted(v[1:], key=lambda x: x[1] if isinstance(x, tuple) else 0, reverse=True)
            final_duplicates[k] = [v[0]] + v_sorted
    
    # Display results
    if final_duplicates:
        print(f"\n{'='*80}")
        print(f"Found {len(final_duplicates)} duplicate group(s) (Threshold: {threshold})")
        print(f"{'='*80}\n")
        
        total_duplicates = sum(len(v) - 1 for v in final_duplicates.values())
        print(f"Total duplicate instances: {total_duplicates}\n")
        
        for group_idx, (original, dupes) in enumerate(final_duplicates.items(), 1):
            file_size_kb = os.path.getsize(original) / 1024
            print(f"Duplicate Group {group_idx} ({len(dupes)} files):")
            print(f"  Primary:   {original} ({file_size_kb:.1f} KB)")
            
            for dupe_info in dupes[1:]:
                if isinstance(dupe_info, tuple):
                    dupe_path, similarity = dupe_info
                    dupe_size_kb = os.path.getsize(dupe_path) / 1024
                    print(f"  Duplicate: {dupe_path} ({dupe_size_kb:.1f} KB) [Similarity: {similarity:.2%}]")
            print()
    else:
        print(f"\nNo duplicates found with threshold {threshold}")
        print("Try lowering the threshold (e.g., --threshold 0.80)")
    
    return final_duplicates


def main():
    parser = argparse.ArgumentParser(
        description="Detect duplicate images using CNN feature extraction (VGG16)"
    )
    parser.add_argument(
        "image_dir",
        help="Path to directory containing images"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Similarity threshold (0-1). Default: 0.85 (catches angle variations). Higher = stricter matching"
    )
    
    args = parser.parse_args()
    
    if not 0 <= args.threshold <= 1:
        print("Error: Threshold must be between 0 and 1")
        return
    
    detect_duplicate_images(args.image_dir, threshold=args.threshold)


if __name__ == "__main__":
    main()