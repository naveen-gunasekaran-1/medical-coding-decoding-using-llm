"""
PyTorch dataset for ICD-10 code prediction.

This module provides a custom PyTorch dataset for loading and preprocessing
training data for the ICD-10 LLM model.
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from transformers import AutoTokenizer
import logging

logger = logging.getLogger(__name__)


class ICD10Dataset(Dataset):
    """
    PyTorch dataset for ICD-10 code prediction.
    
    This dataset loads text descriptions and corresponding ICD-10 codes,
    tokenizes the text, and prepares it for training.
    """
    
    def __init__(self, 
                 data_path: str,
                 tokenizer_name: str = "microsoft/DialoGPT-medium",
                 max_length: int = 512,
                 icd_code_to_id: Optional[Dict[str, int]] = None,
                 split: str = "train"):
        """
        Initialize the ICD-10 dataset.
        
        Args:
            data_path: Path to the CSV file containing training data
            tokenizer_name: Name of the tokenizer to use
            max_length: Maximum sequence length for tokenization
            icd_code_to_id: Mapping from ICD codes to integer IDs
            split: Dataset split ('train', 'val', 'test')
        """
        self.data_path = data_path
        self.tokenizer_name = tokenizer_name
        self.max_length = max_length
        self.split = split
        
        # Load data
        self.data = pd.read_csv(data_path)
        logger.info(f"Loaded {len(self.data)} samples from {data_path}")
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Create ICD code mapping
        if icd_code_to_id is None:
            self.icd_code_to_id = self._create_icd_mapping()
        else:
            self.icd_code_to_id = icd_code_to_id
        
        self.id_to_icd_code = {v: k for k, v in self.icd_code_to_id.items()}
        
        logger.info(f"Created mapping for {len(self.icd_code_to_id)} unique ICD codes")
        
        # Preprocess data
        self.processed_data = self._preprocess_data()
    
    def _create_icd_mapping(self) -> Dict[str, int]:
        """
        Create mapping from ICD codes to integer IDs.
        
        Returns:
            Dictionary mapping ICD codes to integer IDs
        """
        unique_codes = sorted(self.data['icd_code'].unique())
        return {code: idx for idx, code in enumerate(unique_codes)}
    
    def _preprocess_data(self) -> List[Dict]:
        """
        Preprocess the data for training.
        
        Returns:
            List of preprocessed data samples
        """
        processed_samples = []
        
        for _, row in self.data.iterrows():
            # Tokenize text
            text = row['text']
            icd_code = row['icd_code']
            
            # Skip if ICD code not in mapping
            if icd_code not in self.icd_code_to_id:
                continue
            
            # Tokenize input text
            tokenized = self.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            # Create target sequence (ICD code)
            target_text = f"ICD-10: {icd_code}"
            target_tokenized = self.tokenizer(
                target_text,
                truncation=True,
                padding='max_length',
                max_length=64,  # Shorter target sequence
                return_tensors='pt'
            )
            
            processed_samples.append({
                'input_ids': tokenized['input_ids'].squeeze(),
                'attention_mask': tokenized['attention_mask'].squeeze(),
                'target_ids': target_tokenized['input_ids'].squeeze(),
                'target_attention_mask': target_tokenized['attention_mask'].squeeze(),
                'icd_code': icd_code,
                'icd_id': self.icd_code_to_id[icd_code],
                'text': text
            })
        
        logger.info(f"Preprocessed {len(processed_samples)} samples")
        return processed_samples
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.processed_data)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary containing the sample data
        """
        return self.processed_data[idx]
    
    def get_icd_code(self, icd_id: int) -> str:
        """
        Get ICD code from ID.
        
        Args:
            icd_id: Integer ID of the ICD code
            
        Returns:
            ICD code string
        """
        return self.id_to_icd_code.get(icd_id, "UNKNOWN")
    
    def get_icd_id(self, icd_code: str) -> int:
        """
        Get ID from ICD code.
        
        Args:
            icd_code: ICD code string
            
        Returns:
            Integer ID of the ICD code
        """
        return self.icd_code_to_id.get(icd_code, -1)
    
    def get_vocab_size(self) -> int:
        """Get the vocabulary size of the tokenizer."""
        return self.tokenizer.vocab_size
    
    def get_num_classes(self) -> int:
        """Get the number of unique ICD codes."""
        return len(self.icd_code_to_id)


class ICD10ClassificationDataset(Dataset):
    """
    Alternative dataset for ICD-10 code classification.
    
    This dataset treats ICD-10 prediction as a classification problem
    rather than a text generation problem.
    """
    
    def __init__(self, 
                 data_path: str,
                 tokenizer_name: str = "microsoft/DialoGPT-medium",
                 max_length: int = 512,
                 icd_code_to_id: Optional[Dict[str, int]] = None):
        """
        Initialize the ICD-10 classification dataset.
        
        Args:
            data_path: Path to the CSV file containing training data
            tokenizer_name: Name of the tokenizer to use
            max_length: Maximum sequence length for tokenization
            icd_code_to_id: Mapping from ICD codes to integer IDs
        """
        self.data_path = data_path
        self.tokenizer_name = tokenizer_name
        self.max_length = max_length
        
        # Load data
        self.data = pd.read_csv(data_path)
        logger.info(f"Loaded {len(self.data)} samples from {data_path}")
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Create ICD code mapping
        if icd_code_to_id is None:
            self.icd_code_to_id = self._create_icd_mapping()
        else:
            self.icd_code_to_id = icd_code_to_id
        
        self.id_to_icd_code = {v: k for k, v in self.icd_code_to_id.items()}
        
        logger.info(f"Created mapping for {len(self.icd_code_to_id)} unique ICD codes")
        
        # Preprocess data
        self.processed_data = self._preprocess_data()
    
    def _create_icd_mapping(self) -> Dict[str, int]:
        """Create mapping from ICD codes to integer IDs."""
        unique_codes = sorted(self.data['icd_code'].unique())
        return {code: idx for idx, code in enumerate(unique_codes)}
    
    def _preprocess_data(self) -> List[Dict]:
        """Preprocess the data for classification."""
        processed_samples = []
        
        for _, row in self.data.iterrows():
            text = row['text']
            icd_code = row['icd_code']
            
            # Skip if ICD code not in mapping
            if icd_code not in self.icd_code_to_id:
                continue
            
            # Tokenize input text
            tokenized = self.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            processed_samples.append({
                'input_ids': tokenized['input_ids'].squeeze(),
                'attention_mask': tokenized['attention_mask'].squeeze(),
                'labels': torch.tensor(self.icd_code_to_id[icd_code], dtype=torch.long),
                'icd_code': icd_code,
                'text': text
            })
        
        logger.info(f"Preprocessed {len(processed_samples)} samples")
        return processed_samples
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.processed_data)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a sample from the dataset."""
        return self.processed_data[idx]
    
    def get_icd_code(self, icd_id: int) -> str:
        """Get ICD code from ID."""
        return self.id_to_icd_code.get(icd_id, "UNKNOWN")
    
    def get_icd_id(self, icd_code: str) -> int:
        """Get ID from ICD code."""
        return self.icd_code_to_id.get(icd_code, -1)
    
    def get_vocab_size(self) -> int:
        """Get the vocabulary size of the tokenizer."""
        return self.tokenizer.vocab_size
    
    def get_num_classes(self) -> int:
        """Get the number of unique ICD codes."""
        return len(self.icd_code_to_id)


def create_data_loaders(data_path: str,
                       tokenizer_name: str = "microsoft/DialoGPT-medium",
                       batch_size: int = 8,
                       max_length: int = 512,
                       train_split: float = 0.8,
                       val_split: float = 0.1,
                       random_seed: int = 42) -> Tuple[torch.utils.data.DataLoader, 
                                                      torch.utils.data.DataLoader, 
                                                      torch.utils.data.DataLoader]:
    """
    Create train, validation, and test data loaders.
    
    Args:
        data_path: Path to the training data CSV file
        tokenizer_name: Name of the tokenizer to use
        batch_size: Batch size for data loaders
        max_length: Maximum sequence length
        train_split: Fraction of data for training
        val_split: Fraction of data for validation
        random_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Set random seed
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    
    # Load full dataset to get ICD mapping
    full_dataset = ICD10Dataset(data_path, tokenizer_name, max_length)
    icd_code_to_id = full_dataset.icd_code_to_id
    
    # Split data
    data = pd.read_csv(data_path)
    n_samples = len(data)
    
    # Create indices for splitting
    indices = np.random.permutation(n_samples)
    train_end = int(train_split * n_samples)
    val_end = int((train_split + val_split) * n_samples)
    
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]
    
    # Create split datasets
    train_data = data.iloc[train_indices].reset_index(drop=True)
    val_data = data.iloc[val_indices].reset_index(drop=True)
    test_data = data.iloc[test_indices].reset_index(drop=True)
    
    # Save split data
    train_path = data_path.replace('.csv', '_train.csv')
    val_path = data_path.replace('.csv', '_val.csv')
    test_path = data_path.replace('.csv', '_test.csv')
    
    train_data.to_csv(train_path, index=False)
    val_data.to_csv(val_path, index=False)
    test_data.to_csv(test_path, index=False)
    
    # Create datasets
    train_dataset = ICD10Dataset(train_path, tokenizer_name, max_length, icd_code_to_id)
    val_dataset = ICD10Dataset(val_path, tokenizer_name, max_length, icd_code_to_id)
    test_dataset = ICD10Dataset(test_path, tokenizer_name, max_length, icd_code_to_id)
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=2
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2
    )
    
    logger.info(f"Created data loaders: train={len(train_dataset)}, "
                f"val={len(val_dataset)}, test={len(test_dataset)}")
    
    return train_loader, val_loader, test_loader 