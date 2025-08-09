#!/usr/bin/env python3
"""
Main training script for ICD-10 LLM.

This script orchestrates the entire training pipeline including data preparation,
model setup, training, and evaluation.
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Any

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from data.icd10_processor import ICD10DataProcessor
from data.mimic_processor import MIMICDataProcessor
from data.dataset import create_data_loaders
from training.trainer import ICD10Trainer
from models.config import ModelConfig, create_default_configs

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def setup_data(config: Dict[str, Any]) -> str:
    """
    Setup training data.
    
    Args:
        config: Training configuration
        
    Returns:
        Path to training data file
    """
    logger.info("Setting up training data...")
    
    # Create data processors
    icd10_processor = ICD10DataProcessor()
    mimic_processor = MIMICDataProcessor()
    
    # Download and process ICD-10 data
    icd10_data_file = icd10_processor.download_icd10_data()
    icd10_training_data = icd10_processor.create_training_data(
        icd10_data_file,
        num_samples=config.get("icd10_samples", 1000)
    )
    
    # Process MIMIC-III data if available
    mimic_data = mimic_processor.load_mimic_data(
        limit=config.get("mimic_samples", 500)
    )
    mimic_training_data = mimic_processor.create_training_data(mimic_data)
    
    # Combine datasets
    combined_data = icd10_training_data.append(mimic_training_data, ignore_index=True)
    
    # Save combined dataset
    output_path = Path("data/processed/combined_training_data.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined_data.to_csv(output_path, index=False)
    
    logger.info(f"Created combined training dataset with {len(combined_data)} samples")
    logger.info(f"Saved to {output_path}")
    
    return str(output_path)


def setup_model_config(config_path: str) -> ModelConfig:
    """
    Setup model configuration.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        ModelConfig instance
    """
    if not Path(config_path).exists():
        logger.info("Configuration file not found. Creating default configuration...")
        create_default_configs()
        config_path = "configs/model_config.yaml"
    
    return ModelConfig.from_yaml(config_path)


def train_model(config: ModelConfig, data_path: str):
    """
    Train the ICD-10 model.
    
    Args:
        config: Model configuration
        data_path: Path to training data
    """
    logger.info("Starting model training...")
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        data_path=data_path,
        tokenizer_name=config.tokenizer_name,
        batch_size=config.batch_size,
        max_length=config.max_length,
        train_split=config.train_split,
        val_split=config.val_split,
        random_seed=config.random_seed
    )
    
    # Convert config to dictionary
    config_dict = {
        "model_name": config.model_name,
        "tokenizer_name": config.tokenizer_name,
        "max_length": config.max_length,
        "num_classes": config.num_classes,
        "learning_rate": config.learning_rate,
        "batch_size": config.batch_size,
        "num_epochs": config.num_epochs,
        "warmup_steps": config.warmup_steps,
        "weight_decay": config.weight_decay,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "use_lora": config.use_lora,
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "target_modules": config.target_modules,
        "use_4bit": config.use_4bit,
        "output_dir": config.output_dir,
        "save_steps": config.save_steps,
        "eval_steps": config.eval_steps,
        "logging_steps": config.logging_steps,
        "save_total_limit": config.save_total_limit,
        "eval_strategy": config.eval_strategy,
        "metric_for_best_model": config.metric_for_best_model,
        "greater_is_better": config.greater_is_better,
        "load_best_model_at_end": config.load_best_model_at_end,
        "task_type": "generation"  # Default to generation task
    }
    
    # Create trainer
    trainer = ICD10Trainer(
        config=config_dict,
        train_dataset=train_loader.dataset,
        val_dataset=val_loader.dataset,
        test_dataset=test_loader.dataset
    )
    
    # Train model
    trainer.train()
    
    # Evaluate on test set
    test_results = trainer.evaluate()
    
    logger.info("Training completed successfully!")
    logger.info("Test Results:")
    for key, value in test_results.items():
        logger.info(f"  {key}: {value}")
    
    return trainer, test_results


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train ICD-10 LLM")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/model_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--data_path", 
        type=str, 
        default=None,
        help="Path to training data (if not provided, will be generated)"
    )
    parser.add_argument(
        "--skip_data_setup", 
        action="store_true",
        help="Skip data setup if data already exists"
    )
    parser.add_argument(
        "--icd10_samples", 
        type=int, 
        default=1000,
        help="Number of ICD-10 samples to generate"
    )
    parser.add_argument(
        "--mimic_samples", 
        type=int, 
        default=500,
        help="Number of MIMIC-III samples to use"
    )
    
    args = parser.parse_args()
    
    try:
        # Setup configuration
        config = setup_model_config(args.config)
        
        # Setup data if not provided
        if args.data_path is None:
            if not args.skip_data_setup:
                data_config = {
                    "icd10_samples": args.icd10_samples,
                    "mimic_samples": args.mimic_samples
                }
                data_path = setup_data(data_config)
            else:
                data_path = "data/processed/combined_training_data.csv"
                if not Path(data_path).exists():
                    raise FileNotFoundError(f"Training data not found at {data_path}")
        else:
            data_path = args.data_path
        
        # Train model
        trainer, results = train_model(config, data_path)
        
        logger.info("Training pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main() 