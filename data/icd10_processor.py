"""
ICD-10 data processor for downloading and preprocessing ICD-10-CM codes.

This module handles the download, parsing, and preprocessing of ICD-10-CM data
from official sources to create training datasets for the LLM.
"""

import os
import json
import pandas as pd
import requests
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


class ICD10DataProcessor:
    """
    Processor for ICD-10-CM data download and preprocessing.
    
    This class handles downloading ICD-10-CM codes from official sources,
    parsing the hierarchical structure, and creating training datasets.
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the ICD-10 data processor.
        
        Args:
            data_dir: Directory to store processed data
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.embeddings_dir = self.data_dir / "embeddings"
        
        # Create directories if they don't exist
        for dir_path in [self.raw_dir, self.processed_dir, self.embeddings_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def download_icd10_data(self, year: str = "2024") -> str:
        """
        Download ICD-10-CM data from official sources.
        
        Args:
            year: Year of ICD-10-CM data to download
            
        Returns:
            Path to downloaded data file
        """
        # Note: In a real implementation, you would download from official sources
        # For demonstration, we'll create sample data
        logger.info(f"Downloading ICD-10-CM data for year {year}")
        
        # Sample ICD-10-CM codes with descriptions
        sample_codes = {
            "A00.0": "Cholera due to Vibrio cholerae 01, biovar cholerae",
            "E11.9": "Type 2 diabetes mellitus without complications",
            "I10": "Essential (primary) hypertension",
            "J44.9": "Chronic obstructive pulmonary disease, unspecified",
            "K21.9": "Gastro-esophageal reflux disease without esophagitis",
            "M79.3": "Sciatica, unspecified side",
            "N18.9": "Chronic kidney disease, unspecified",
            "R50.9": "Fever, unspecified",
            "S72.001A": "Unspecified fracture of right femoral neck, initial encounter",
            "Z23": "Encounter for immunization"
        }
        
        # Create sample data file
        data_file = self.raw_dir / f"icd10_cm_{year}.json"
        
        icd_data = []
        for code, description in sample_codes.items():
            icd_data.append({
                "code": code,
                "description": description,
                "category": self._get_category_from_code(code),
                "year": year
            })
        
        with open(data_file, 'w') as f:
            json.dump(icd_data, f, indent=2)
        
        logger.info(f"Downloaded ICD-10-CM data to {data_file}")
        return str(data_file)
    
    def _get_category_from_code(self, code: str) -> str:
        """
        Extract category from ICD-10 code.
        
        Args:
            code: ICD-10 code
            
        Returns:
            Category of the code
        """
        # ICD-10 categories based on first letter
        categories = {
            'A': 'Infectious and parasitic diseases',
            'B': 'Neoplasms',
            'C': 'Diseases of the blood and blood-forming organs',
            'D': 'Endocrine, nutritional and metabolic diseases',
            'E': 'Mental and behavioural disorders',
            'F': 'Diseases of the nervous system',
            'G': 'Diseases of the eye and adnexa',
            'H': 'Diseases of the ear and mastoid process',
            'I': 'Diseases of the circulatory system',
            'J': 'Diseases of the respiratory system',
            'K': 'Diseases of the digestive system',
            'L': 'Diseases of the skin and subcutaneous tissue',
            'M': 'Diseases of the musculoskeletal system and connective tissue',
            'N': 'Diseases of the genitourinary system',
            'O': 'Pregnancy, childbirth and the puerperium',
            'P': 'Conditions originating in the perinatal period',
            'Q': 'Congenital malformations, deformations and chromosomal abnormalities',
            'R': 'Symptoms, signs and abnormal clinical and laboratory findings',
            'S': 'Injury, poisoning and certain other consequences of external causes',
            'T': 'External causes of morbidity and mortality',
            'V': 'Factors influencing health status and contact with health services',
            'Z': 'Codes for special purposes'
        }
        
        first_char = code[0].upper()
        return categories.get(first_char, "Unknown")
    
    def create_training_data(self, 
                           data_file: str,
                           num_samples: int = 1000,
                           include_synonyms: bool = True) -> pd.DataFrame:
        """
        Create training dataset from ICD-10 data.
        
        Args:
            data_file: Path to ICD-10 data file
            num_samples: Number of training samples to generate
            include_synonyms: Whether to include synonym variations
            
        Returns:
            DataFrame with training samples
        """
        logger.info("Creating training dataset from ICD-10 data")
        
        # Load ICD-10 data
        with open(data_file, 'r') as f:
            icd_data = json.load(f)
        
        training_samples = []
        
        for _ in tqdm(range(num_samples), desc="Generating training samples"):
            # Randomly select an ICD code
            icd_entry = icd_data[_ % len(icd_data)]
            
            # Generate various text descriptions
            descriptions = self._generate_text_variations(
                icd_entry["description"], 
                include_synonyms
            )
            
            for description in descriptions:
                training_samples.append({
                    "text": description,
                    "icd_code": icd_entry["code"],
                    "category": icd_entry["category"],
                    "original_description": icd_entry["description"]
                })
        
        df = pd.DataFrame(training_samples)
        
        # Save training data
        output_file = self.processed_dir / "training_data.csv"
        df.to_csv(output_file, index=False)
        
        logger.info(f"Created training dataset with {len(df)} samples")
        logger.info(f"Saved to {output_file}")
        
        return df
    
    def _generate_text_variations(self, 
                                description: str, 
                                include_synonyms: bool) -> List[str]:
        """
        Generate variations of ICD-10 descriptions for training.
        
        Args:
            description: Original ICD-10 description
            include_synonyms: Whether to include synonym variations
            
        Returns:
            List of text variations
        """
        variations = [description]
        
        if include_synonyms:
            # Add common medical synonyms and variations
            synonyms = {
                "diabetes mellitus": ["diabetes", "diabetic", "DM"],
                "hypertension": ["high blood pressure", "HTN", "elevated BP"],
                "chronic obstructive pulmonary disease": ["COPD", "chronic bronchitis", "emphysema"],
                "gastro-esophageal reflux disease": ["GERD", "acid reflux", "heartburn"],
                "sciatica": ["sciatic nerve pain", "radiating leg pain"],
                "chronic kidney disease": ["CKD", "renal failure", "kidney disease"],
                "fever": ["pyrexia", "elevated temperature", "hyperthermia"]
            }
            
            for original, synonym_list in synonyms.items():
                if original.lower() in description.lower():
                    for synonym in synonym_list:
                        new_desc = description.lower().replace(original.lower(), synonym.lower())
                        variations.append(new_desc.title())
        
        # Add clinical note style variations
        clinical_variations = [
            f"Patient presents with {description.lower()}",
            f"Diagnosis: {description}",
            f"Clinical findings consistent with {description.lower()}",
            f"History of {description.lower()}",
            f"Complaint of {description.lower()}"
        ]
        
        variations.extend(clinical_variations)
        
        return variations
    
    def create_embeddings(self, 
                         model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> str:
        """
        Create embeddings for ICD-10 codes and descriptions.
        
        Args:
            model_name: Name of the sentence transformer model to use
            
        Returns:
            Path to embeddings file
        """
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
            
            logger.info(f"Creating embeddings using {model_name}")
            
            # Load model
            model = SentenceTransformer(model_name)
            
            # Load ICD-10 data
            data_file = self.raw_dir / "icd10_cm_2024.json"
            with open(data_file, 'r') as f:
                icd_data = json.load(f)
            
            # Create texts for embedding
            texts = []
            codes = []
            
            for entry in icd_data:
                # Combine code and description
                text = f"{entry['code']}: {entry['description']}"
                texts.append(text)
                codes.append(entry['code'])
            
            # Generate embeddings
            embeddings = model.encode(texts, show_progress_bar=True)
            
            # Save embeddings
            embeddings_file = self.embeddings_dir / "icd10_embeddings.npz"
            np.savez(embeddings_file, 
                    embeddings=embeddings, 
                    codes=codes, 
                    texts=texts)
            
            logger.info(f"Saved embeddings to {embeddings_file}")
            return str(embeddings_file)
            
        except ImportError:
            logger.warning("sentence-transformers not available. Skipping embeddings creation.")
            return ""
    
    def get_statistics(self, data_file: str) -> Dict:
        """
        Get statistics about the ICD-10 dataset.
        
        Args:
            data_file: Path to ICD-10 data file
            
        Returns:
            Dictionary with dataset statistics
        """
        with open(data_file, 'r') as f:
            icd_data = json.load(f)
        
        # Count by category
        categories = {}
        for entry in icd_data:
            cat = entry['category']
            categories[cat] = categories.get(cat, 0) + 1
        
        # Code length statistics
        code_lengths = [len(entry['code']) for entry in icd_data]
        
        stats = {
            "total_codes": len(icd_data),
            "categories": categories,
            "avg_code_length": sum(code_lengths) / len(code_lengths),
            "min_code_length": min(code_lengths),
            "max_code_length": max(code_lengths)
        }
        
        return stats


def main():
    """Main function to demonstrate ICD-10 data processing."""
    processor = ICD10DataProcessor()
    
    # Download data
    data_file = processor.download_icd10_data()
    
    # Create training data
    training_df = processor.create_training_data(data_file, num_samples=500)
    
    # Create embeddings
    embeddings_file = processor.create_embeddings()
    
    # Get statistics
    stats = processor.get_statistics(data_file)
    print("Dataset Statistics:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main() 