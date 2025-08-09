#!/usr/bin/env python3
"""
Medical Coding LLM Training Script - Initial Setup
"""

import pandas as pd
import numpy as np
import torch
import json
import re
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import logging
from datetime import datetime
from tqdm.auto import tqdm

# Core ML libraries
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, 
    TrainingArguments, Trainer, DataCollatorForLanguageModeling
)
from datasets import Dataset, DatasetDict
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import bitsandbytes as bnb

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def initial_setup():
    """Initial setup and validation"""
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        logger.error("CUDA not available! This script requires GPU.")
        return False
    
    logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Create data directory structure
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)
    
    # Check if required data files exist
    required_files = [
        "cpt_procedures.csv",
        "icd9_diagnoses.csv", 
        "icd_crosswalk.csv",
        "icd10_diagnoses.csv",
        "icd10_pcs.csv",
        "mimic_procedures.csv",
        "clinical_notes.csv"
    ]
    
    missing_files = []
    for file in required_files:
        if not (data_dir / file).exists():
            missing_files.append(file)
    
    if missing_files:
        logger.warning(f"Missing required data files: {missing_files}")
        print("\nRequired data files in ./data/ directory:")
        print("1. cpt_procedures.csv - Your CPT dataset")
        print("2. icd9_diagnoses.csv - Your ICD-9 diagnoses dataset")
        print("3. icd_crosswalk.csv - Your ICD-9 to ICD-10 crosswalk")
        print("4. icd10_diagnoses.csv - Your ICD-10 diagnoses dataset")
        print("5. icd10_pcs.csv - Your ICD-10-PCS procedures dataset")
        print("6. mimic_procedures.csv - Your MIMIC procedures dataset")
        print("7. clinical_notes.csv - Your clinical notes dataset")
        return False
    
    logger.info("All required data files found!")
    return True

# Entry point setup
if __name__ == "__main__":
    print("Medical Coding LLM Training Script")
    print("==================================")
    print()
    
    if initial_setup():
        print("✅ Initial setup complete - ready to proceed with training!")
        # Continue with main() function...
    else:
        print("❌ Setup failed - please check requirements and data files")