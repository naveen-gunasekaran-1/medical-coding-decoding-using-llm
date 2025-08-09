"""
Logging utilities for ICD-10 LLM project.

This module provides centralized logging configuration and utilities
for consistent logging across the entire project.
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import json
from datetime import datetime


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    include_timestamp: bool = True
) -> logging.Logger:
    """
    Setup logging configuration for the project.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file (optional)
        log_format: Format string for log messages
        include_timestamp: Whether to include timestamp in log filename
        
    Returns:
        Configured logger instance
    """
    # Create logs directory if it doesn't exist
    if log_file is None:
        logs_dir = Path("logs")
        logs_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") if include_timestamp else ""
        log_file = logs_dir / f"icd10_llm{timestamp}.log"
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ],
        force=True
    )
    
    # Create logger
    logger = logging.getLogger("icd10_llm")
    logger.setLevel(getattr(logging, level.upper()))
    
    # Add custom formatter for better readability
    formatter = logging.Formatter(
        fmt=log_format,
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Update handlers with formatter
    for handler in logger.handlers:
        handler.setFormatter(formatter)
    
    logger.info(f"Logging configured - Level: {level}, File: {log_file}")
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the specified name.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return logging.getLogger(f"icd10_llm.{name}")


class StructuredLogger:
    """
    Structured logger for JSON-formatted logs.
    """
    
    def __init__(self, name: str):
        """
        Initialize structured logger.
        
        Args:
            name: Logger name
        """
        self.logger = logging.getLogger(f"icd10_llm.{name}")
    
    def _format_message(self, message: str, **kwargs) -> str:
        """
        Format message with additional context.
        
        Args:
            message: Log message
            **kwargs: Additional context
            
        Returns:
            Formatted message
        """
        if kwargs:
            context = json.dumps(kwargs, default=str)
            return f"{message} | Context: {context}"
        return message
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self.logger.info(self._format_message(message, **kwargs))
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self.logger.warning(self._format_message(message, **kwargs))
    
    def error(self, message: str, **kwargs):
        """Log error message."""
        self.logger.error(self._format_message(message, **kwargs))
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self.logger.debug(self._format_message(message, **kwargs))
    
    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self.logger.critical(self._format_message(message, **kwargs))


def log_training_metrics(
    logger: logging.Logger,
    epoch: int,
    train_loss: float,
    val_loss: Optional[float] = None,
    val_accuracy: Optional[float] = None,
    val_f1: Optional[float] = None,
    **kwargs
):
    """
    Log training metrics in a structured format.
    
    Args:
        logger: Logger instance
        epoch: Current epoch
        train_loss: Training loss
        val_loss: Validation loss
        val_accuracy: Validation accuracy
        val_f1: Validation F1 score
        **kwargs: Additional metrics
    """
    metrics = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_f1": val_f1,
        **kwargs
    }
    
    # Remove None values
    metrics = {k: v for k, v in metrics.items() if v is not None}
    
    logger.info(f"Training metrics: {json.dumps(metrics, indent=2)}")


def log_prediction(
    logger: logging.Logger,
    text: str,
    predicted_code: str,
    true_code: Optional[str] = None,
    confidence: Optional[float] = None,
    inference_time: Optional[float] = None,
    **kwargs
):
    """
    Log prediction results.
    
    Args:
        logger: Logger instance
        text: Input text
        predicted_code: Predicted ICD code
        true_code: True ICD code (if available)
        confidence: Prediction confidence
        inference_time: Inference time
        **kwargs: Additional context
    """
    prediction_data = {
        "text": text[:100] + "..." if len(text) > 100 else text,  # Truncate long text
        "predicted_code": predicted_code,
        "true_code": true_code,
        "confidence": confidence,
        "inference_time": inference_time,
        "correct": true_code == predicted_code if true_code else None,
        **kwargs
    }
    
    # Remove None values
    prediction_data = {k: v for k, v in prediction_data.items() if v is not None}
    
    logger.info(f"Prediction: {json.dumps(prediction_data, indent=2)}")


def log_model_info(
    logger: logging.Logger,
    model_name: str,
    model_size: Optional[str] = None,
    num_parameters: Optional[int] = None,
    device: Optional[str] = None,
    **kwargs
):
    """
    Log model information.
    
    Args:
        logger: Logger instance
        model_name: Name of the model
        model_size: Size of the model
        num_parameters: Number of parameters
        device: Device used
        **kwargs: Additional model info
    """
    model_info = {
        "model_name": model_name,
        "model_size": model_size,
        "num_parameters": num_parameters,
        "device": device,
        **kwargs
    }
    
    # Remove None values
    model_info = {k: v for k, v in model_info.items() if v is not None}
    
    logger.info(f"Model info: {json.dumps(model_info, indent=2)}")


def log_error(
    logger: logging.Logger,
    error: Exception,
    context: Optional[Dict[str, Any]] = None,
    include_traceback: bool = True
):
    """
    Log error with context.
    
    Args:
        logger: Logger instance
        error: Exception object
        context: Additional context
        include_traceback: Whether to include traceback
    """
    error_data = {
        "error_type": type(error).__name__,
        "error_message": str(error),
        "context": context or {}
    }
    
    if include_traceback:
        import traceback
        error_data["traceback"] = traceback.format_exc()
    
    logger.error(f"Error occurred: {json.dumps(error_data, indent=2)}")


# Convenience function for quick setup
def quick_setup_logging(level: str = "INFO") -> logging.Logger:
    """
    Quick setup for logging with default configuration.
    
    Args:
        level: Logging level
        
    Returns:
        Logger instance
    """
    return setup_logging(level=level)


if __name__ == "__main__":
    # Example usage
    logger = setup_logging(level="DEBUG")
    
    # Test structured logging
    structured_logger = StructuredLogger("test")
    structured_logger.info("Test message", user_id=123, action="test")
    
    # Test metric logging
    log_training_metrics(
        logger,
        epoch=1,
        train_loss=0.5,
        val_loss=0.4,
        val_accuracy=0.85,
        val_f1=0.83
    )
    
    # Test prediction logging
    log_prediction(
        logger,
        text="Patient has diabetes",
        predicted_code="E11.9",
        true_code="E11.9",
        confidence=0.95,
        inference_time=0.1
    ) 