import pandas as pd
import numpy as np
import re
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import logging
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

class MedicalCodingDataProcessor:
    """Process multiple medical coding datasets into unified training format"""
    
    def __init__(self, data_dir: str = "./data/raw/"):
        self.data_dir = Path(data_dir)
        self.code_mappings = {}  # ICD-9 to ICD-10 mappings
        self.descriptions = {}   # Code to description mappings
        
    def load_datasets(self) -> Dict:
        """Load all 7 datasets in sequence"""
        datasets = {}
        
        logger.info("Loading CPT procedures dataset...")
        datasets['cpt'] = self.load_cpt_data()
        
        logger.info("Loading ICD-9 diagnoses dataset...")
        datasets['icd9_diag'] = self.load_icd9_diagnoses()
        
        logger.info("Loading ICD-9 to ICD-10 crosswalk...")
        datasets['crosswalk'] = self.load_crosswalk()
        
        logger.info("Loading ICD-10 diagnoses...")
        datasets['icd10_diag'] = self.load_icd10_diagnoses()
        
        logger.info("Loading ICD-10-PCS procedures...")
        datasets['icd10_pcs'] = self.load_icd10_pcs()
        
        logger.info("Loading MIMIC procedures...")
        datasets['mimic_proc'] = self.load_mimic_procedures()
        
        logger.info("Loading MIMIC clinical notes...")
        datasets['clinical_notes'] = self.load_clinical_notes()
        
        return datasets
    
    def load_cpt_data(self) -> pd.DataFrame:
        """Load CPT procedures with descriptions"""
        df = pd.read_csv(self.data_dir / "cpt_procedures.csv")
        
        # Clean and standardize CPT codes
        df['CPT_CD'] = df['CPT_CD'].astype(str)
        df['full_description'] = df['SECTIONHEADER'] + " - " + df['SUBSECTIONHEADER']
        
        logger.info(f"Loaded {len(df)} CPT procedures")
        return df
    
    def load_icd9_diagnoses(self) -> pd.DataFrame:
        """Load ICD-9 diagnoses from MIMIC"""
        df = pd.read_csv(self.data_dir / "icd9_diagnoses.csv")
        
        # Standardize ICD-9 codes
        df['icd_code'] = df['icd_code'].astype(str)
        
        logger.info(f"Loaded {len(df)} ICD-9 diagnoses")
        return df
    
    def load_crosswalk(self) -> pd.DataFrame:
        """Load ICD-9 to ICD-10 crosswalk and build mapping dictionaries"""
        df = pd.read_csv(self.data_dir / "icd_crosswalk.csv")
        
        # Standardize codes
        df['icd9'] = df['icd9'].astype(str)
        df['icd10'] = df['icd10'].astype(str)
        
        # Build mapping dictionaries for quick lookups
        for _, row in df.iterrows():
            self.code_mappings[row['icd9']] = row['icd10']
            self.descriptions[row['icd10']] = row['description']
        
        logger.info(f"Loaded {len(df)} crosswalk mappings")
        logger.info(f"Built {len(self.code_mappings)} ICD-9 to ICD-10 mappings")
        return df
    
    def load_icd10_diagnoses(self) -> pd.DataFrame:
        """Load ICD-10 diagnoses with descriptions"""
        df = pd.read_csv(self.data_dir / "icd10_diagnoses.csv")
        
        # Standardize codes
        df['code'] = df['code'].astype(str)
        
        # Update descriptions dictionary
        for _, row in df.iterrows():
            self.descriptions[row['code']] = row['description']
        
        logger.info(f"Loaded {len(df)} ICD-10 diagnoses")
        return df
    
    def load_icd10_pcs(self) -> pd.DataFrame:
        """Load ICD-10-PCS procedures"""
        df = pd.read_csv(self.data_dir / "icd10_pcs.csv")
        
        # Filter for valid codes only
        df = df[df['valid_flag'] == 1]
        df['code'] = df['code'].astype(str)
        
        # Update descriptions dictionary
        for _, row in df.iterrows():
            self.descriptions[row['code']] = row['description']
        
        logger.info(f"Loaded {len(df)} valid ICD-10-PCS procedures")
        return df
    
    def load_mimic_procedures(self) -> pd.DataFrame:
        """Load MIMIC procedures (both ICD-9 and ICD-10)"""
        df = pd.read_csv(self.data_dir / "mimic_procedures.csv")
        
        # Standardize codes
        df['icd_code'] = df['icd_code'].astype(str)
        
        logger.info(f"Loaded {len(df)} MIMIC procedures")
        return df
    
    def load_clinical_notes(self) -> pd.DataFrame:
        """Load MIMIC clinical notes and clean text"""
        df = pd.read_csv(self.data_dir / "clinical_notes.csv")
        
        # Handle missing text
        df['text'] = df['text'].fillna('')
        
        # Clean text data
        logger.info("Cleaning clinical text...")
        df['clean_text'] = df['text'].apply(self.clean_clinical_text)
        
        # Filter out empty or invalid notes
        original_count = len(df)
        df = df[df['clean_text'] != '']
        logger.info(f"Loaded {len(df)} clinical notes (filtered from {original_count})")
        
        return df
    
    def clean_clinical_text(self, text: str) -> str:
        """Clean and standardize clinical text"""
        if pd.isna(text) or text == '':
            return ''
        
        # Remove PHI placeholders and clean formatting
        text = re.sub(r'___+', '[REDACTED]', text)  # Replace underscores with redacted
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single space
        text = text.strip()
        
        # Filter out very short or very long notes
        if len(text) < 100 or len(text) > 8000:
            return ''
            
        return text
    
    def get_patient_code_mappings(self, datasets: Dict) -> Dict:
        """Map patients to their diagnosis and procedure codes"""
        patient_codes = {}
        
        # Process ICD-9 diagnoses
        logger.info("Processing ICD-9 diagnoses...")
        for _, row in tqdm(datasets['icd9_diag'].iterrows(), desc="ICD-9 diagnoses"):
            key = (row['subject_id'], row['hadm_id'])
            
            if key not in patient_codes:
                patient_codes[key] = {'diagnoses': [], 'procedures': []}
            
            code_info = {
                'code': row['icd_code'],
                'version': 9,
                'sequence': row['seq_num'],
                'description': self.get_code_description(row['icd_code'], 9)
            }
            patient_codes[key]['diagnoses'].append(code_info)
        
        # Process procedures if available
        if 'mimic_proc' in datasets:
            logger.info("Processing MIMIC procedures...")
            for _, row in tqdm(datasets['mimic_proc'].iterrows(), desc="MIMIC procedures"):
                key = (row['subject_id'], row['hadm_id'])
                
                if key not in patient_codes:
                    patient_codes[key] = {'diagnoses': [], 'procedures': []}
                
                code_info = {
                    'code': row['icd_code'],
                    'version': row['icd_version'],
                    'sequence': row['seq_num'],
                    'description': self.get_code_description(row['icd_code'], row['icd_version'])
                }
                patient_codes[key]['procedures'].append(code_info)
        
        logger.info(f"Created mappings for {len(patient_codes)} patient admissions")
        return patient_codes
    
    def get_code_description(self, code: str, version: int) -> str:
        """Get description for a medical code"""
        # Try direct lookup first
        if code in self.descriptions:
            return self.descriptions[code]
        
        # For ICD-9 codes, try mapping to ICD-10 first
        if version == 9 and code in self.code_mappings:
            icd10_code = self.code_mappings[code]
            if icd10_code in self.descriptions:
                return self.descriptions[icd10_code]
        
        return f"Unknown code: {code}"
    
    def create_training_pairs(self, datasets: Dict) -> List[Dict]:
        """Create training pairs from all datasets"""
        training_pairs = []
        
        logger.info("Creating training pairs from clinical notes...")
        
        # Get patient-level code mappings
        patient_codes = self.get_patient_code_mappings(datasets)
        
        # Create pairs from clinical notes + associated codes
        notes_df = datasets['clinical_notes']
        
        for _, note in tqdm(notes_df.iterrows(), desc="Processing clinical notes"):
            if note['clean_text'] == '':
                continue
                
            subject_id = note['subject_id']
            hadm_id = note.get('hadm_id', None)
            
            # Get codes for this patient/admission
            codes_info = patient_codes.get((subject_id, hadm_id), {})
            
            if not codes_info:
                continue
            
            # Create training example
            training_pair = self.create_training_example(
                note['clean_text'], 
                codes_info,
                note['note_type']
            )
            
            if training_pair:
                training_pairs.append(training_pair)
        
        # Add code description pairs for additional training
        logger.info("Adding code description training pairs...")
        training_pairs.extend(self.create_description_pairs())
        
        logger.info(f"Created {len(training_pairs)} total training pairs")
        return training_pairs
    
    def create_training_example(self, text: str, codes_info: Dict, note_type: str) -> Optional[Dict]:
        """Create a single training example from clinical text and codes"""
        diagnoses = codes_info.get('diagnoses', [])
        procedures = codes_info.get('procedures', [])
        
        # Skip if no codes available
        if not diagnoses and not procedures:
            return None
        
        # Sort by sequence number (primary codes first)
        diagnoses.sort(key=lambda x: x.get('sequence', 999))
        procedures.sort(key=lambda x: x.get('sequence', 999))
        
        # Format output text
        output_parts = []
        
        if diagnoses:
            # Limit to top 10 diagnoses
            diag_codes = []
            for diag in diagnoses[:10]:
                diag_codes.append(f"{diag['code']}: {diag['description']}")
            output_parts.append(f"DIAGNOSES: {'; '.join(diag_codes)}")
        
        if procedures:
            # Limit to top 5 procedures
            proc_codes = []
            for proc in procedures[:5]:
                proc_codes.append(f"{proc['code']}: {proc['description']}")
            output_parts.append(f"PROCEDURES: {'; '.join(proc_codes)}")
        
        output_text = " | ".join(output_parts)
        
        return {
            'input_text': text,
            'output_text': output_text,
            'note_type': note_type,
            'num_diagnoses': len(diagnoses),
            'num_procedures': len(procedures)
        }
    
    def create_description_pairs(self) -> List[Dict]:
        """Create training pairs from code descriptions for reverse lookup"""
        pairs = []
        
        for code, description in self.descriptions.items():
            if description and description != f"Unknown code: {code}":
                pairs.append({
                    'input_text': f"What is the medical code for: {description}",
                    'output_text': f"The ICD code is: {code}",
                    'note_type': 'code_lookup',
                    'num_diagnoses': 1,
                    'num_procedures': 0
                })
        
        logger.info(f"Created {len(pairs)} code description pairs")
        return pairs

# Usage example
if __name__ == "__main__":
    # Initialize processor
    processor = MedicalCodingDataProcessor(data_dir="/Users/naveengunasekaran/Downloads/icd-llm/data/raw")
    
    # Load all datasets
    datasets = processor.load_datasets()
    
    # Create training pairs
    training_pairs = processor.create_training_pairs(datasets)
    
    print(f"Processing complete! Created {len(training_pairs)} training examples")
    
    # Show sample training pair
    if training_pairs:
        sample = training_pairs[0]
        print("\n" + "="*50)
        print("SAMPLE TRAINING PAIR:")
        print("="*50)
        print(f"Input ({sample['note_type']}):")
        print(sample['input_text'][:500] + "...")
        print(f"\nOutput:")
        print(sample['output_text'])
        print(f"Diagnoses: {sample['num_diagnoses']}, Procedures: {sample['num_procedures']}")