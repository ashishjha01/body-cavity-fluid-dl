"""
Batch prediction script.
"""
import os
import argparse
import pandas as pd
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from models.model_factory import load_model


def batch_predict(
    model_path: str,
    input_dir: str,
    batch_size: int = 32,
    target_size: tuple = (224, 224)
) -> pd.DataFrame:
    """
    Predict classes for all images in a directory.
    
    Args:
        model_path: Path to trained model
        input_dir: Input directory with images
        batch_size: Batch size
        target_size: Target image size
    
    Returns:
        DataFrame with predictions
    """
    # Load model
    model = load_model(model_path)
    
    # Create data generator
    datagen = ImageDataGenerator(rescale=1./255)
    generator = datagen.flow_from_directory(
        input_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    # Predict
    predictions = model.predict(generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Get file names
    filenames = generator.filenames
    class_names = list(generator.class_indices.keys())
    
    # Create results DataFrame
    results = []
    for i, filename in enumerate(filenames):
        results.append({
            'filename': filename,
            'predicted_class': class_names[predicted_classes[i]],
            'confidence': float(predictions[i][predicted_classes[i]]),
            'benign_probability': float(predictions[i][0]),
            'malignant_probability': float(predictions[i][1])
        })
    
    return pd.DataFrame(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Batch prediction')
    parser.add_argument('--model_path', required=True, help='Path to trained model')
    parser.add_argument('--input_dir', required=True, help='Input directory')
    parser.add_argument('--output_csv', required=True, help='Output CSV file')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--target_size', type=int, nargs=2, default=[224, 224])
    
    args = parser.parse_args()
    
    df = batch_predict(
        args.model_path,
        args.input_dir,
        args.batch_size,
        tuple(args.target_size)
    )
    
    df.to_csv(args.output_csv, index=False)
    print(f"Predictions saved to: {args.output_csv}")
    print(f"Total predictions: {len(df)}")

