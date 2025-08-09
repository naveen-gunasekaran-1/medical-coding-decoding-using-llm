"""
Custom trainer for ICD-10 LLM fine-tuning.

This module implements a custom trainer class that extends the Hugging Face
Trainer with additional functionality for ICD-10 code prediction tasks.
"""

import os
import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from transformers import (
    Trainer, 
    TrainingArguments, 
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification
)
from peft import LoraConfig, get_peft_model, TaskType
import mlflow
import mlflow.pytorch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

from ..data.dataset import ICD10Dataset, ICD10ClassificationDataset
from ..models.icd10_model import ICD10Model, ICD10ClassificationModel

logger = logging.getLogger(__name__)


class ICD10Trainer:
    """
    Custom trainer for ICD-10 LLM fine-tuning.
    
    This trainer extends the Hugging Face Trainer with additional functionality
    for ICD-10 code prediction, including MLflow integration and custom metrics.
    """
    
    def __init__(self, 
                 config: Dict[str, Any],
                 train_dataset: ICD10Dataset,
                 val_dataset: Optional[ICD10Dataset] = None,
                 test_dataset: Optional[ICD10Dataset] = None):
        """
        Initialize the ICD-10 trainer.
        
        Args:
            config: Training configuration dictionary
            train_dataset: Training dataset
            val_dataset: Validation dataset
            test_dataset: Test dataset
        """
        self.config = config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        
        # Initialize model and tokenizer
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
        # MLflow setup
        self.setup_mlflow()
        
        logger.info("Initialized ICD-10 trainer")
    
    def setup_mlflow(self):
        """Setup MLflow for experiment tracking."""
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("icd10_llm")
        
        # Log configuration
        mlflow.log_params(self.config)
        
        logger.info("MLflow setup completed")
    
    def setup_model(self):
        """Setup the model for training."""
        model_name = self.config.get("model_name", "microsoft/DialoGPT-medium")
        use_lora = self.config.get("use_lora", True)
        use_4bit = self.config.get("use_4bit", True)
        task_type = self.config.get("task_type", "generation")
        
        logger.info(f"Setting up model: {model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Create model based on task type
        if task_type == "classification":
            self.model = self._setup_classification_model(model_name, use_lora, use_4bit)
        else:
            self.model = self._setup_generation_model(model_name, use_lora, use_4bit)
        
        logger.info("Model setup completed")
    
    def _setup_generation_model(self, model_name: str, use_lora: bool, use_4bit: bool):
        """Setup model for text generation task."""
        # Load base model
        if use_4bit:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                device_map="auto"
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16
            )
        
        # Setup LoRA if enabled
        if use_lora:
            lora_config = LoraConfig(
                r=self.config.get("lora_r", 16),
                lora_alpha=self.config.get("lora_alpha", 32),
                target_modules=self.config.get("target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"]),
                lora_dropout=self.config.get("lora_dropout", 0.1),
                bias="none",
                task_type=TaskType.CAUSAL_LM
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
        
        return model
    
    def _setup_classification_model(self, model_name: str, use_lora: bool, use_4bit: bool):
        """Setup model for classification task."""
        num_classes = self.config.get("num_classes", 100)
        
        # Load base model
        if use_4bit:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_classes,
                quantization_config=quantization_config,
                device_map="auto"
            )
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_classes,
                torch_dtype=torch.float16
            )
        
        # Setup LoRA if enabled
        if use_lora:
            lora_config = LoraConfig(
                r=self.config.get("lora_r", 16),
                lora_alpha=self.config.get("lora_alpha", 32),
                target_modules=self.config.get("target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"]),
                lora_dropout=self.config.get("lora_dropout", 0.1),
                bias="none",
                task_type=TaskType.SEQ_CLS
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
        
        return model
    
    def setup_trainer(self):
        """Setup the Hugging Face Trainer."""
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.get("output_dir", "models"),
            learning_rate=self.config.get("learning_rate", 5e-5),
            per_device_train_batch_size=self.config.get("batch_size", 8),
            per_device_eval_batch_size=self.config.get("batch_size", 8),
            num_train_epochs=self.config.get("num_epochs", 10),
            warmup_steps=self.config.get("warmup_steps", 100),
            weight_decay=self.config.get("weight_decay", 0.01),
            gradient_accumulation_steps=self.config.get("gradient_accumulation_steps", 4),
            save_steps=self.config.get("save_steps", 500),
            eval_steps=self.config.get("eval_steps", 500),
            logging_steps=self.config.get("logging_steps", 100),
            save_total_limit=self.config.get("save_total_limit", 3),
            eval_strategy=self.config.get("eval_strategy", "steps"),
            metric_for_best_model=self.config.get("metric_for_best_model", "eval_loss"),
            greater_is_better=self.config.get("greater_is_better", False),
            load_best_model_at_end=self.config.get("load_best_model_at_end", True),
            remove_unused_columns=False,
            push_to_hub=False,
            report_to=None,
            dataloader_pin_memory=False,
            fp16=True,
            fp16_eval=True,
            dataloader_num_workers=2
        )
        
        # Create trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            tokenizer=self.tokenizer,
            compute_metrics=self.compute_metrics,
            data_collator=self.data_collator_fn
        )
        
        logger.info("Trainer setup completed")
    
    def compute_metrics(self, eval_pred):
        """
        Compute evaluation metrics.
        
        Args:
            eval_pred: Tuple of predictions and labels
            
        Returns:
            Dictionary of metrics
        """
        predictions, labels = eval_pred
        
        # For generation task, we need to decode predictions
        if self.config.get("task_type", "generation") == "generation":
            return self._compute_generation_metrics(predictions, labels)
        else:
            return self._compute_classification_metrics(predictions, labels)
    
    def _compute_generation_metrics(self, predictions, labels):
        """Compute metrics for generation task."""
        # Decode predictions and labels
        decoded_preds = self.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # Extract ICD codes
        pred_codes = [self._extract_icd_code(pred) for pred in decoded_preds]
        true_codes = [self._extract_icd_code(label) for label in decoded_labels]
        
        # Calculate metrics
        accuracy = accuracy_score(true_codes, pred_codes)
        
        # Calculate precision, recall, F1 for each code
        unique_codes = list(set(true_codes + pred_codes))
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_codes, pred_codes, average='weighted', zero_division=0
        )
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    def _compute_classification_metrics(self, predictions, labels):
        """Compute metrics for classification task."""
        # Convert logits to predictions
        pred_ids = np.argmax(predictions, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(labels, pred_ids)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, pred_ids, average='weighted', zero_division=0
        )
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    def _extract_icd_code(self, text: str) -> str:
        """Extract ICD-10 code from text."""
        import re
        
        # Pattern for ICD-10 codes
        icd_pattern = r'[A-Z]\d{2}(?:\.\d{1,2}[A-Z]?)?'
        matches = re.findall(icd_pattern, text)
        
        if matches:
            return matches[0]
        else:
            return "UNKNOWN"
    
    def data_collator_fn(self, features):
        """
        Custom data collator for batching.
        
        Args:
            features: List of features from dataset
            
        Returns:
            Batched features
        """
        # For generation task
        if self.config.get("task_type", "generation") == "generation":
            return self._collate_generation_features(features)
        else:
            return self._collate_classification_features(features)
    
    def _collate_generation_features(self, features):
        """Collate features for generation task."""
        batch = {}
        
        # Stack input features
        batch['input_ids'] = torch.stack([f['input_ids'] for f in features])
        batch['attention_mask'] = torch.stack([f['attention_mask'] for f in features])
        
        # Stack target features
        batch['labels'] = torch.stack([f['target_ids'] for f in features])
        
        return batch
    
    def _collate_classification_features(self, features):
        """Collate features for classification task."""
        batch = {}
        
        # Stack input features
        batch['input_ids'] = torch.stack([f['input_ids'] for f in features])
        batch['attention_mask'] = torch.stack([f['attention_mask'] for f in features])
        batch['labels'] = torch.stack([f['labels'] for f in features])
        
        return batch
    
    def train(self):
        """Train the model."""
        logger.info("Starting training...")
        
        # Setup model and trainer if not already done
        if self.model is None:
            self.setup_model()
        if self.trainer is None:
            self.setup_trainer()
        
        # Start training
        with mlflow.start_run():
            # Log model parameters
            mlflow.log_params({
                "model_name": self.config.get("model_name"),
                "num_train_samples": len(self.train_dataset),
                "num_val_samples": len(self.val_dataset) if self.val_dataset else 0
            })
            
            # Train the model
            train_result = self.trainer.train()
            
            # Log training metrics
            mlflow.log_metrics({
                "train_loss": train_result.training_loss,
                "train_runtime": train_result.metrics.get("train_runtime", 0),
                "train_samples_per_second": train_result.metrics.get("train_samples_per_second", 0)
            })
            
            # Evaluate on validation set
            if self.val_dataset:
                eval_result = self.trainer.evaluate()
                mlflow.log_metrics({
                    "eval_loss": eval_result.get("eval_loss", 0),
                    "eval_accuracy": eval_result.get("eval_accuracy", 0),
                    "eval_precision": eval_result.get("eval_precision", 0),
                    "eval_recall": eval_result.get("eval_recall", 0),
                    "eval_f1": eval_result.get("eval_f1", 0)
                })
            
            # Save model
            output_dir = self.config.get("output_dir", "models")
            self.trainer.save_model(output_dir)
            self.tokenizer.save_pretrained(output_dir)
            
            # Log model artifacts
            mlflow.pytorch.log_model(self.model, "model")
            
            logger.info(f"Training completed. Model saved to {output_dir}")
    
    def evaluate(self, dataset=None):
        """
        Evaluate the model on a dataset.
        
        Args:
            dataset: Dataset to evaluate on (defaults to test dataset)
            
        Returns:
            Evaluation results
        """
        if dataset is None:
            dataset = self.test_dataset
        
        if dataset is None:
            raise ValueError("No dataset provided for evaluation")
        
        logger.info(f"Evaluating model on {len(dataset)} samples")
        
        # Setup trainer if not already done
        if self.trainer is None:
            self.setup_trainer()
        
        # Evaluate
        results = self.trainer.evaluate(eval_dataset=dataset)
        
        # Log results
        logger.info("Evaluation results:")
        for key, value in results.items():
            logger.info(f"  {key}: {value}")
        
        return results
    
    def predict(self, texts: List[str]) -> List[str]:
        """
        Make predictions on new texts.
        
        Args:
            texts: List of medical texts
            
        Returns:
            List of predicted ICD codes
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call setup_model() first.")
        
        # Tokenize inputs
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.get("max_length", 512),
            padding=True
        )
        
        # Move to device
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Make predictions
        with torch.no_grad():
            if self.config.get("task_type", "generation") == "generation":
                outputs = self.model.generate(
                    **inputs,
                    max_length=64,
                    num_beams=3,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
                
                # Decode predictions
                predictions = []
                for output in outputs:
                    prediction = self.tokenizer.decode(output, skip_special_tokens=True)
                    icd_code = self._extract_icd_code(prediction)
                    predictions.append(icd_code)
            else:
                outputs = self.model(**inputs)
                logits = outputs.logits
                predicted_ids = torch.argmax(logits, dim=1)
                
                # Convert to ICD codes
                predictions = []
                for predicted_id in predicted_ids:
                    icd_code = self.train_dataset.get_icd_code(predicted_id.item())
                    predictions.append(icd_code)
        
        return predictions


def train_icd10_model(config_path: str, data_path: str):
    """
    Main training function.
    
    Args:
        config_path: Path to training configuration file
        data_path: Path to training data file
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Create datasets
    train_dataset = ICD10Dataset(
        data_path.replace('.csv', '_train.csv'),
        tokenizer_name=config.get("tokenizer_name", "microsoft/DialoGPT-medium"),
        max_length=config.get("max_length", 512)
    )
    
    val_dataset = ICD10Dataset(
        data_path.replace('.csv', '_val.csv'),
        tokenizer_name=config.get("tokenizer_name", "microsoft/DialoGPT-medium"),
        max_length=config.get("max_length", 512),
        icd_code_to_id=train_dataset.icd_code_to_id
    )
    
    test_dataset = ICD10Dataset(
        data_path.replace('.csv', '_test.csv'),
        tokenizer_name=config.get("tokenizer_name", "microsoft/DialoGPT-medium"),
        max_length=config.get("max_length", 512),
        icd_code_to_id=train_dataset.icd_code_to_id
    )
    
    # Create trainer
    trainer = ICD10Trainer(config, train_dataset, val_dataset, test_dataset)
    
    # Train model
    trainer.train()
    
    # Evaluate on test set
    test_results = trainer.evaluate()
    
    logger.info("Training completed successfully!")
    return trainer, test_results


if __name__ == "__main__":
    # Example usage
    config = {
        "model_name": "microsoft/DialoGPT-medium",
        "task_type": "generation",
        "use_lora": True,
        "use_4bit": True,
        "learning_rate": 5e-5,
        "batch_size": 8,
        "num_epochs": 5,
        "max_length": 512
    }
    
    # This would be called with actual data
    # train_icd10_model("config.json", "data/processed/training_data.csv") 