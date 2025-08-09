"""
ICD-10 model evaluator for comprehensive performance assessment.

This module provides comprehensive evaluation capabilities for ICD-10
code prediction models, including various metrics and analysis tools.
"""

import os
import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from ..models.icd10_model import ICD10Model, ICD10ClassificationModel
from ..data.dataset import ICD10Dataset

logger = logging.getLogger(__name__)


class ICD10Evaluator:
    """
    Comprehensive evaluator for ICD-10 LLM models.
    
    This class provides various evaluation methods including accuracy,
    precision, recall, F1-score, confusion matrix analysis, and
    detailed error analysis.
    """
    
    def __init__(self, 
                 model_path: str,
                 test_data_path: str,
                 config: Optional[Dict[str, Any]] = None):
        """
        Initialize the ICD-10 evaluator.
        
        Args:
            model_path: Path to the trained model
            test_data_path: Path to test data
            config: Model configuration
        """
        self.model_path = model_path
        self.test_data_path = test_data_path
        self.config = config or {}
        
        # Initialize model and dataset
        self.model = None
        self.test_dataset = None
        self.results = {}
        
        logger.info(f"Initialized evaluator for model: {model_path}")
    
    def load_model(self, task_type: str = "generation"):
        """
        Load the trained model.
        
        Args:
            task_type: Type of task ('generation' or 'classification')
        """
        logger.info(f"Loading model from {self.model_path}")
        
        if task_type == "classification":
            self.model = ICD10ClassificationModel()
        else:
            self.model = ICD10Model()
        
        self.model.load_model(self.model_path, task_type=task_type)
        
        logger.info("Model loaded successfully")
    
    def load_test_data(self, 
                      tokenizer_name: str = "microsoft/DialoGPT-medium",
                      max_length: int = 512):
        """
        Load test dataset.
        
        Args:
            tokenizer_name: Name of the tokenizer
            max_length: Maximum sequence length
        """
        logger.info(f"Loading test data from {self.test_data_path}")
        
        self.test_dataset = ICD10Dataset(
            self.test_data_path,
            tokenizer_name=tokenizer_name,
            max_length=max_length
        )
        
        logger.info(f"Loaded {len(self.test_dataset)} test samples")
    
    def evaluate(self, 
                task_type: str = "generation",
                batch_size: int = 32) -> Dict[str, Any]:
        """
        Perform comprehensive evaluation.
        
        Args:
            task_type: Type of task ('generation' or 'classification')
            batch_size: Batch size for evaluation
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info("Starting comprehensive evaluation...")
        
        # Load model and data if not already loaded
        if self.model is None:
            self.load_model(task_type)
        if self.test_dataset is None:
            self.load_test_data()
        
        # Get predictions and true labels
        predictions, true_labels = self._get_predictions_and_labels(
            task_type, batch_size
        )
        
        # Calculate metrics
        metrics = self._calculate_metrics(predictions, true_labels)
        
        # Perform detailed analysis
        analysis = self._perform_detailed_analysis(predictions, true_labels)
        
        # Combine results
        self.results = {
            "metrics": metrics,
            "analysis": analysis,
            "predictions": predictions,
            "true_labels": true_labels
        }
        
        logger.info("Evaluation completed")
        return self.results
    
    def _get_predictions_and_labels(self, 
                                   task_type: str, 
                                   batch_size: int) -> Tuple[List[str], List[str]]:
        """
        Get predictions and true labels for all test samples.
        
        Args:
            task_type: Type of task
            batch_size: Batch size for processing
            
        Returns:
            Tuple of (predictions, true_labels)
        """
        predictions = []
        true_labels = []
        
        # Process in batches
        for i in tqdm(range(0, len(self.test_dataset), batch_size), 
                     desc="Evaluating"):
            batch_end = min(i + batch_size, len(self.test_dataset))
            batch_data = [self.test_dataset[j] for j in range(i, batch_end)]
            
            # Extract texts and labels
            texts = [item['text'] for item in batch_data]
            labels = [item['icd_code'] for item in batch_data]
            
            # Get predictions
            if task_type == "generation":
                batch_predictions = self.model.predict_icd_codes_batch(texts)
            else:
                batch_predictions = self.model.predict_icd_codes_batch(texts)
            
            predictions.extend(batch_predictions)
            true_labels.extend(labels)
        
        return predictions, true_labels
    
    def _calculate_metrics(self, 
                          predictions: List[str], 
                          true_labels: List[str]) -> Dict[str, float]:
        """
        Calculate evaluation metrics.
        
        Args:
            predictions: List of predicted ICD codes
            true_labels: List of true ICD codes
            
        Returns:
            Dictionary of metrics
        """
        logger.info("Calculating metrics...")
        
        # Basic accuracy
        accuracy = accuracy_score(true_labels, predictions)
        
        # Precision, recall, F1
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted', zero_division=0
        )
        
        # Per-class metrics
        per_class_precision, per_class_recall, per_class_f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average=None, zero_division=0
        )
        
        # Calculate exact match accuracy
        exact_matches = sum(1 for p, t in zip(predictions, true_labels) if p == t)
        exact_match_accuracy = exact_matches / len(predictions)
        
        # Calculate partial match accuracy (first 3 characters)
        partial_matches = sum(1 for p, t in zip(predictions, true_labels) 
                            if p[:3] == t[:3] if len(p) >= 3 and len(t) >= 3 else False)
        partial_match_accuracy = partial_matches / len(predictions)
        
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "exact_match_accuracy": exact_match_accuracy,
            "partial_match_accuracy": partial_match_accuracy,
            "per_class_precision": per_class_precision.tolist(),
            "per_class_recall": per_class_recall.tolist(),
            "per_class_f1": per_class_f1.tolist()
        }
        
        return metrics
    
    def _perform_detailed_analysis(self, 
                                  predictions: List[str], 
                                  true_labels: List[str]) -> Dict[str, Any]:
        """
        Perform detailed error analysis.
        
        Args:
            predictions: List of predicted ICD codes
            true_labels: List of true ICD codes
            
        Returns:
            Dictionary with detailed analysis
        """
        logger.info("Performing detailed analysis...")
        
        # Create DataFrame for analysis
        df = pd.DataFrame({
            'true_label': true_labels,
            'prediction': predictions,
            'correct': [p == t for p, t in zip(predictions, true_labels)]
        })
        
        # Error analysis
        error_df = df[~df['correct']].copy()
        
        # Most common errors
        error_counts = error_df.groupby(['true_label', 'prediction']).size().reset_index(name='count')
        error_counts = error_counts.sort_values('count', ascending=False)
        
        # Most difficult codes to predict
        code_difficulty = df.groupby('true_label')['correct'].agg(['count', 'sum', 'mean']).reset_index()
        code_difficulty.columns = ['icd_code', 'total_samples', 'correct_predictions', 'accuracy']
        code_difficulty = code_difficulty.sort_values('accuracy')
        
        # Confusion matrix for top codes
        top_codes = df['true_label'].value_counts().head(20).index
        top_df = df[df['true_label'].isin(top_codes)]
        
        if len(top_df) > 0:
            cm = confusion_matrix(top_df['true_label'], top_df['prediction'], labels=top_codes)
        else:
            cm = np.array([])
        
        analysis = {
            "total_samples": len(df),
            "correct_predictions": df['correct'].sum(),
            "incorrect_predictions": (~df['correct']).sum(),
            "overall_accuracy": df['correct'].mean(),
            "most_common_errors": error_counts.head(10).to_dict('records'),
            "most_difficult_codes": code_difficulty.head(10).to_dict('records'),
            "easiest_codes": code_difficulty.tail(10).to_dict('records'),
            "confusion_matrix": cm.tolist() if len(cm) > 0 else [],
            "top_codes": top_codes.tolist()
        }
        
        return analysis
    
    def generate_report(self, output_dir: str = "evaluation_results"):
        """
        Generate comprehensive evaluation report.
        
        Args:
            output_dir: Directory to save evaluation results
        """
        if not self.results:
            raise ValueError("No evaluation results available. Run evaluate() first.")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Generating evaluation report in {output_path}")
        
        # Save results as JSON
        with open(output_path / "evaluation_results.json", 'w') as f:
            json.dump(self.results, f, indent=2)
        
        # Generate summary report
        self._generate_summary_report(output_path)
        
        # Generate visualizations
        self._generate_visualizations(output_path)
        
        # Generate detailed error analysis
        self._generate_error_analysis(output_path)
        
        logger.info(f"Evaluation report generated in {output_path}")
    
    def _generate_summary_report(self, output_path: Path):
        """Generate summary report."""
        metrics = self.results["metrics"]
        analysis = self.results["analysis"]
        
        report = f"""
ICD-10 LLM Evaluation Report
============================

Model Performance Summary:
- Overall Accuracy: {metrics['accuracy']:.4f}
- Precision: {metrics['precision']:.4f}
- Recall: {metrics['recall']:.4f}
- F1-Score: {metrics['f1_score']:.4f}
- Exact Match Accuracy: {metrics['exact_match_accuracy']:.4f}
- Partial Match Accuracy: {metrics['partial_match_accuracy']:.4f}

Dataset Statistics:
- Total Test Samples: {analysis['total_samples']}
- Correct Predictions: {analysis['correct_predictions']}
- Incorrect Predictions: {analysis['incorrect_predictions']}

Most Difficult ICD Codes:
"""
        
        for code_info in analysis['most_difficult_codes'][:5]:
            report += f"- {code_info['icd_code']}: {code_info['accuracy']:.3f} ({code_info['correct_predictions']}/{code_info['total_samples']})\n"
        
        report += "\nMost Common Errors:\n"
        for error in analysis['most_common_errors'][:5]:
            report += f"- {error['true_label']} → {error['prediction']}: {error['count']} times\n"
        
        with open(output_path / "summary_report.txt", 'w') as f:
            f.write(report)
    
    def _generate_visualizations(self, output_path: Path):
        """Generate visualization plots."""
        metrics = self.results["metrics"]
        analysis = self.results["analysis"]
        
        # Set style
        plt.style.use('default')
        
        # 1. Accuracy comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        accuracy_types = ['Overall', 'Exact Match', 'Partial Match']
        accuracy_values = [
            metrics['accuracy'],
            metrics['exact_match_accuracy'],
            metrics['partial_match_accuracy']
        ]
        
        bars = ax.bar(accuracy_types, accuracy_values, color=['#2E86AB', '#A23B72', '#F18F01'])
        ax.set_ylabel('Accuracy')
        ax.set_title('ICD-10 Code Prediction Accuracy Comparison')
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, accuracy_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(output_path / "accuracy_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Confusion matrix heatmap
        if len(analysis['confusion_matrix']) > 0:
            fig, ax = plt.subplots(figsize=(12, 10))
            cm = np.array(analysis['confusion_matrix'])
            
            # Normalize confusion matrix
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                       xticklabels=analysis['top_codes'],
                       yticklabels=analysis['top_codes'],
                       ax=ax)
            ax.set_title('Normalized Confusion Matrix (Top 20 Codes)')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            
            plt.tight_layout()
            plt.savefig(output_path / "confusion_matrix.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Code difficulty distribution
        fig, ax = plt.subplots(figsize=(12, 6))
        difficulty_df = pd.DataFrame(analysis['most_difficult_codes'])
        
        if len(difficulty_df) > 0:
            ax.bar(range(len(difficulty_df)), difficulty_df['accuracy'], color='#E74C3C')
            ax.set_xlabel('ICD Codes (sorted by difficulty)')
            ax.set_ylabel('Accuracy')
            ax.set_title('ICD Code Prediction Difficulty Distribution')
            ax.set_ylim(0, 1)
            
            # Add some code labels
            if len(difficulty_df) <= 20:
                ax.set_xticks(range(len(difficulty_df)))
                ax.set_xticklabels(difficulty_df['icd_code'], rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(output_path / "code_difficulty.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _generate_error_analysis(self, output_path: Path):
        """Generate detailed error analysis."""
        analysis = self.results["analysis"]
        
        # Create error analysis DataFrame
        error_df = pd.DataFrame(analysis['most_common_errors'])
        
        if len(error_df) > 0:
            # Save error analysis
            error_df.to_csv(output_path / "error_analysis.csv", index=False)
            
            # Generate error patterns report
            error_report = "Error Analysis Report\n"
            error_report += "====================\n\n"
            
            error_report += "Top 10 Most Common Errors:\n"
            for i, error in enumerate(analysis['most_common_errors'][:10], 1):
                error_report += f"{i}. {error['true_label']} → {error['prediction']}: {error['count']} occurrences\n"
            
            error_report += "\nMost Difficult Codes:\n"
            for i, code in enumerate(analysis['most_difficult_codes'][:10], 1):
                error_report += f"{i}. {code['icd_code']}: {code['accuracy']:.3f} accuracy\n"
            
            with open(output_path / "error_analysis.txt", 'w') as f:
                f.write(error_report)


def evaluate_model(model_path: str, 
                  test_data_path: str, 
                  config: Optional[Dict[str, Any]] = None,
                  output_dir: str = "evaluation_results") -> Dict[str, Any]:
    """
    Convenience function to evaluate a model.
    
    Args:
        model_path: Path to the trained model
        test_data_path: Path to test data
        config: Model configuration
        output_dir: Directory to save results
        
    Returns:
        Evaluation results
    """
    evaluator = ICD10Evaluator(model_path, test_data_path, config)
    results = evaluator.evaluate()
    evaluator.generate_report(output_dir)
    
    return results


if __name__ == "__main__":
    # Example usage
    model_path = "models/best_model"
    test_data_path = "data/processed/training_data_test.csv"
    
    # Evaluate model
    results = evaluate_model(model_path, test_data_path)
    
    print("Evaluation completed!")
    print(f"Accuracy: {results['metrics']['accuracy']:.4f}")
    print(f"F1-Score: {results['metrics']['f1_score']:.4f}") 