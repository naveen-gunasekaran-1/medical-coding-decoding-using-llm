"""
API module for ICD-10 LLM deployment.

This module provides FastAPI-based deployment for the ICD-10 LLM model
with Redis caching and real-time inference capabilities.
"""

from .main import app
from .models import PredictionRequest, PredictionResponse

__all__ = ["app", "PredictionRequest", "PredictionResponse"] 