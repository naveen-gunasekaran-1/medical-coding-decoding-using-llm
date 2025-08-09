#!/usr/bin/env python3
"""
Demo script for ICD-10 LLM project.

This script demonstrates the complete workflow from data preparation
to model training, evaluation, and API deployment.
"""

import os
import sys
import json
import time
from pathlib import Path
import argparse

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from data.icd10_processor import ICD10DataProcessor
from data.data_preprocessor import MIMICDataProcessor
from data.dataset import create_data_loaders
from models.icd10_model import ICD10Model
from training.trainer import ICD10Trainer
from evaluation.evaluator import ICD10Evaluator
from utils.logger import setup_logging

def demo_data_preparation():
    """Demonstrate data preparation."""
    print("\n" + "="*50)
    print("1. DATA PREPARATION")
    print("="*50)
    
    # Initialize processors
    icd10_processor = ICD10DataProcessor()
    mimic_processor = MIMICDataProcessor()
    
    # Download ICD-10 data
    print("Downloading ICD-10 data...")
    icd10_data_file = icd10_processor.download_icd10_data()
    icd10_training_data = icd10_processor.create_training_data(
        icd10_data_file, 
        num_samples=200,  # Small sample for demo
        include_synonyms=True
    )
    
    # Process MIMIC-III data
    print("Processing MIMIC-III data...")
    mimic_data = mimic_processor.load_mimic_data(limit=100)
    mimic_training_data = mimic_processor.create_training_data(mimic_data)
    
    # Combine datasets
    combined_data = icd10_training_data.append(mimic_training_data, ignore_index=True)
    combined_data.to_csv("data/processed/demo_training_data.csv", index=False)
    
    print(f"✓ Created training dataset with {len(combined_data)} samples")
    print(f"✓ Unique ICD codes: {combined_data['icd_code'].nunique()}")
    
    return "data/processed/demo_training_data.csv"

def demo_model_training(data_path):
    """Demonstrate model training."""
    print("\n" + "="*50)
    print("2. MODEL TRAINING")
    print("="*50)
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        data_path=data_path,
        tokenizer_name="microsoft/DialoGPT-medium",
        batch_size=4,
        max_length=256,
        train_split=0.8,
        val_split=0.1,
        random_seed=42
    )
    
    # Training configuration
    config = {
        "model_name": "microsoft/DialoGPT-medium",
        "tokenizer_name": "microsoft/DialoGPT-medium",
        "max_length": 256,
        "num_classes": train_loader.dataset.get_num_classes(),
        "learning_rate": 5e-5,
        "batch_size": 4,
        "num_epochs": 2,  # Very short for demo
        "warmup_steps": 20,
        "weight_decay": 0.01,
        "gradient_accumulation_steps": 2,
        "use_lora": True,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
        "use_4bit": True,
        "output_dir": "models/demo_model",
        "save_steps": 50,
        "eval_steps": 50,
        "logging_steps": 25,
        "save_total_limit": 2,
        "eval_strategy": "steps",
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "load_best_model_at_end": True,
        "task_type": "generation"
    }
    
    # Initialize and train
    print("Initializing trainer...")
    trainer = ICD10Trainer(
        config=config,
        train_dataset=train_loader.dataset,
        val_dataset=val_loader.dataset,
        test_dataset=test_loader.dataset
    )
    
    print("Starting training...")
    trainer.train()
    
    print("✓ Training completed!")
    return "models/demo_model", config

def demo_evaluation(model_path, config):
    """Demonstrate model evaluation."""
    print("\n" + "="*50)
    print("3. MODEL EVALUATION")
    print("="*50)
    
    # Evaluate model
    print("Evaluating model...")
    evaluator = ICD10Evaluator(
        model_path=model_path,
        test_data_path="data/processed/demo_training_data_test.csv",
        config=config
    )
    
    results = evaluator.evaluate(task_type="generation", batch_size=8)
    evaluator.generate_report("evaluation_results/demo")
    
    print("✓ Evaluation completed!")
    print(f"✓ Accuracy: {results['metrics']['accuracy']:.4f}")
    print(f"✓ F1-Score: {results['metrics']['f1_score']:.4f}")
    
    return results

def demo_inference(model_path):
    """Demonstrate model inference."""
    print("\n" + "="*50)
    print("4. MODEL INFERENCE")
    print("="*50)
    
    # Load model
    print("Loading trained model...")
    model = ICD10Model()
    model.load_model(model_path, task_type="generation")
    
    # Test predictions
    test_texts = [
        "Patient presents with type 2 diabetes mellitus without complications",
        "Essential hypertension diagnosed",
        "Chronic obstructive pulmonary disease, unspecified",
        "Patient has gastro-esophageal reflux disease",
        "Sciatica pain in the lower back and leg"
    ]
    
    print("Making predictions...")
    for text in test_texts:
        prediction = model.predict_icd_code(text)
        print(f"Text: {text[:50]}...")
        print(f"Predicted ICD-10: {prediction}\n")
    
    print("✓ Inference completed!")

def demo_api_deployment():
    """Demonstrate API deployment."""
    print("\n" + "="*50)
    print("5. API DEPLOYMENT")
    print("="*50)
    
    print("To start the API server, run:")
    print("python api/main.py")
    print("\nThen visit:")
    print("- API Documentation: http://localhost:8000/docs")
    print("- Health Check: http://localhost:8000/health")
    print("- Model Info: http://localhost:8000/model/info")
    
    print("\nExample API usage:")
    print("""
import requests

# Single prediction
response = requests.post("http://localhost:8000/predict", json={
    "text": "Patient presents with type 2 diabetes mellitus without complications"
})
print(response.json())

# Batch prediction
response = requests.post("http://localhost:8000/predict/batch", json=[
    {"text": "Essential hypertension diagnosed"},
    {"text": "Chronic obstructive pulmonary disease, unspecified"}
])
print(response.json())
    """)
    
    print("✓ API deployment guide provided!")

def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="ICD-10 LLM Demo")
    parser.add_argument("--skip-training", action="store_true", help="Skip model training")
    parser.add_argument("--skip-evaluation", action="store_true", help="Skip model evaluation")
    parser.add_argument("--skip-inference", action="store_true", help="Skip model inference")
    parser.add_argument("--skip-api", action="store_true", help="Skip API deployment demo")
    
    args = parser.parse_args()
    
    print("ICD-10 LLM Demo")
    print("="*50)
    print("This demo will show the complete workflow for training")
    print("and deploying an ICD-10 code prediction model.")
    print("\nNote: This is a demonstration with reduced data and training time.")
    print("For production use, increase data size and training epochs.")
    
    try:
        # Setup logging
        logger = setup_logging(level="INFO")
        
        # Data preparation
        data_path = demo_data_preparation()
        
        # Model training
        if not args.skip_training:
            model_path, config = demo_model_training(data_path)
        else:
            model_path = "models/demo_model"
            config = {}
        
        # Model evaluation
        if not args.skip_evaluation:
            results = demo_evaluation(model_path, config)
        
        # Model inference
        if not args.skip_inference:
            demo_inference(model_path)
        
        # API deployment
        if not args.skip_api:
            demo_api_deployment()
        
        print("\n" + "="*50)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("="*50)
        print("\nNext steps:")
        print("1. Review the generated files and results")
        print("2. Experiment with different configurations")
        print("3. Scale up with more data and longer training")
        print("4. Deploy the API for production use")
        
    except Exception as e:
        print(f"\nDemo failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 