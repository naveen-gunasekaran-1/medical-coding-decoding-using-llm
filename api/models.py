"""
Pydantic models for ICD-10 LLM API.

This module defines the request and response schemas for the FastAPI
application using Pydantic models.
"""

from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field
from datetime import datetime


class PredictionRequest(BaseModel):
    """
    Request model for ICD-10 code prediction.
    """
    text: str = Field(..., description="Medical text description", min_length=1, max_length=2000)
    use_cache: Optional[bool] = Field(True, description="Whether to use Redis caching")


class PredictionResponse(BaseModel):
    """
    Response model for ICD-10 code prediction.
    """
    icd_code: str = Field(..., description="Predicted ICD-10 code")
    text: str = Field(..., description="Input medical text")
    confidence: float = Field(..., description="Prediction confidence score", ge=0.0, le=1.0)
    inference_time: float = Field(..., description="Inference time in seconds")
    cached: bool = Field(..., description="Whether the result was served from cache")
    model_info: Dict[str, Any] = Field(..., description="Model information")


class HealthResponse(BaseModel):
    """
    Response model for health check endpoint.
    """
    status: str = Field(..., description="Overall health status")
    model_status: str = Field(..., description="Model health status")
    redis_status: str = Field(..., description="Redis connection status")
    timestamp: float = Field(..., description="Unix timestamp")
    error: Optional[str] = Field(None, description="Error message if any")


class BatchPredictionRequest(BaseModel):
    """
    Request model for batch ICD-10 code prediction.
    """
    texts: List[str] = Field(..., description="List of medical text descriptions", min_items=1, max_items=32)
    use_cache: Optional[bool] = Field(True, description="Whether to use Redis caching")


class ModelInfoResponse(BaseModel):
    """
    Response model for model information endpoint.
    """
    model_name: str = Field(..., description="Name of the model")
    num_classes: int = Field(..., description="Number of unique ICD codes")
    use_lora: bool = Field(..., description="Whether LoRA is used")
    use_4bit: bool = Field(..., description="Whether 4-bit quantization is used")
    device: str = Field(..., description="Device used for inference")
    vocab_size: int = Field(..., description="Vocabulary size")
    model_type: str = Field(..., description="Type of model")
    trainable_parameters: Optional[int] = Field(None, description="Number of trainable parameters")


class CacheStatsResponse(BaseModel):
    """
    Response model for cache statistics endpoint.
    """
    total_cache_entries: int = Field(..., description="Total number of cache entries")
    cache_size_mb: float = Field(..., description="Estimated cache size in MB")
    redis_connected: bool = Field(..., description="Whether Redis is connected")


class ErrorResponse(BaseModel):
    """
    Response model for error endpoints.
    """
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Error timestamp")


# Example request and response schemas for documentation
class ExamplePredictionRequest(BaseModel):
    """
    Example prediction request for API documentation.
    """
    text: str = Field(
        "Patient presents with type 2 diabetes mellitus without complications",
        description="Medical text description"
    )
    use_cache: bool = Field(True, description="Whether to use Redis caching")


class ExamplePredictionResponse(BaseModel):
    """
    Example prediction response for API documentation.
    """
    icd_code: str = Field("E11.9", description="Predicted ICD-10 code")
    text: str = Field(
        "Patient presents with type 2 diabetes mellitus without complications",
        description="Input medical text"
    )
    confidence: float = Field(0.95, description="Prediction confidence score")
    inference_time: float = Field(0.125, description="Inference time in seconds")
    cached: bool = Field(False, description="Whether the result was served from cache")
    model_info: Dict[str, Any] = Field(
        {
            "model_name": "microsoft/DialoGPT-medium",
            "num_classes": 100,
            "use_lora": True,
            "use_4bit": True,
            "device": "cuda",
            "vocab_size": 50257,
            "model_type": "PeftModel"
        },
        description="Model information"
    )


class ExampleBatchRequest(BaseModel):
    """
    Example batch prediction request for API documentation.
    """
    texts: List[str] = Field(
        [
            "Patient presents with type 2 diabetes mellitus without complications",
            "Essential hypertension diagnosed",
            "Chronic obstructive pulmonary disease, unspecified"
        ],
        description="List of medical text descriptions"
    )
    use_cache: bool = Field(True, description="Whether to use Redis caching")


# API documentation examples
PREDICTION_EXAMPLE = {
    "summary": "Predict ICD-10 code for medical text",
    "description": "Predicts the appropriate ICD-10 code for a given medical text description.",
    "value": {
        "text": "Patient presents with type 2 diabetes mellitus without complications",
        "use_cache": True
    }
}

BATCH_PREDICTION_EXAMPLE = {
    "summary": "Predict ICD-10 codes for multiple medical texts",
    "description": "Predicts ICD-10 codes for a batch of medical text descriptions.",
    "value": [
        {
            "text": "Patient presents with type 2 diabetes mellitus without complications",
            "use_cache": True
        },
        {
            "text": "Essential hypertension diagnosed",
            "use_cache": True
        },
        {
            "text": "Chronic obstructive pulmonary disease, unspecified",
            "use_cache": True
        }
    ]
}

HEALTH_EXAMPLE = {
    "summary": "Health check response",
    "description": "Returns the health status of the API and its components.",
    "value": {
        "status": "healthy",
        "model_status": "healthy",
        "redis_status": "healthy",
        "timestamp": 1640995200.0
    }
}

MODEL_INFO_EXAMPLE = {
    "summary": "Model information",
    "description": "Returns detailed information about the loaded model.",
    "value": {
        "model_name": "microsoft/DialoGPT-medium",
        "num_classes": 100,
        "use_lora": True,
        "use_4bit": True,
        "device": "cuda",
        "vocab_size": 50257,
        "model_type": "PeftModel",
        "trainable_parameters": 1048576
    }
}

CACHE_STATS_EXAMPLE = {
    "summary": "Cache statistics",
    "description": "Returns statistics about the Redis cache.",
    "value": {
        "total_cache_entries": 150,
        "cache_size_mb": 0.15,
        "redis_connected": True
    }
} 