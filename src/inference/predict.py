"""
Single image prediction script.
"""
import os
import argparse
import json
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image

from models.model_factory import load_model


def predict_image(
    model_path: str,
    image_path: str,
    target_size: tuple = (224, 224)
) -> dict:
    """
    Predict class for a single image.
    
    Args:
        model_path: Path to trained model
        image_path: Path to image file
        target_size: Target image size
    
    Returns:
        Dictionary with prediction results
    """
    # Load model
    model = load_model(model_path)
    
    # Load and preprocess image
    img = image.load_img(image_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    
    # Predict
    predictions = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_class])
    
    class_names = ['Benign', 'Malignant']
    
    result = {
        'image_path': image_path,
        'predicted_class': class_names[predicted_class],
        'confidence': confidence,
        'probabilities': {
            'benign': float(predictions[0][0]),
            'malignant': float(predictions[0][1])
        }
    }
    
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict single image')
    parser.add_argument('--model_path', required=True, help='Path to trained model')
    parser.add_argument('--image_path', required=True, help='Path to image')
    parser.add_argument('--output_json', help='Output JSON file')
    parser.add_argument('--target_size', type=int, nargs=2, default=[224, 224])
    
    args = parser.parse_args()
    
    result = predict_image(
        args.model_path,
        args.image_path,
        tuple(args.target_size)
    )
    
    print(f"Predicted: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.4f}")
    
    if args.output_json:
        with open(args.output_json, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to: {args.output_json}")

