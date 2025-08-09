"""
Utility functions for ICD-10 LLM project.

This module contains various utility functions and helpers used
throughout the project.
"""

from .logger import setup_logging
from .metrics import calculate_medical_metrics

__all__ = ["setup_logging", "calculate_medical_metrics"] 