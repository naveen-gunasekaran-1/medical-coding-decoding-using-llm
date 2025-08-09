#!/usr/bin/env python3
"""
Medical Coding LLM Training Script
Fine-tune Mistral 7B for medical coding using multiple datasets
Requires: CUDA GPU, transformers, datasets, peft, bitsandbytes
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

class MedicalCodingDataProcessor:
    """Process multiple medical coding datasets into unified training format"""
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.code_mappings = {}
        self.descriptions = {}
        
    def load_datasets(self) -> Dict:
        """Load all 7 datasets"""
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
        # Dataset 1: CPT procedures
        df = pd.read_csv(self.data_dir / "cpt_procedures.csv")
        # Clean and standardize
        df['CPT_CD'] = df['CPT_CD'].astype(str)
        df['full_description'] = df['SECTIONHEADER'] + " - " + df['SUBSECTIONHEADER']
        return df
    
    def load_icd9_diagnoses(self) -> pd.DataFrame:
        """Load ICD-9 diagnoses from MIMIC"""
        # Dataset 2: ICD-9 diagnoses
        df = pd.read_csv(self.data_dir / "icd9_diagnoses.csv")
        df['icd_code'] = df['icd_code'].astype(str)
        return df
    
    def load_crosswalk(self) -> pd.DataFrame:
        """Load ICD-9 to ICD-10 crosswalk"""
        # Dataset 3: ICD-9 to ICD-10 mapping
        df = pd.read_csv(self.data_dir / "icd_crosswalk.csv")
        df['icd9'] = df['icd9'].astype(str)
        df['icd10'] = df['icd10'].astype(str)
        
        # Build mapping dictionaries
        for _, row in df.iterrows():
            self.code_mappings[row['icd9']] = row['icd10']
            self.descriptions[row['icd10']] = row['description']
            
        return df
    
    def load_icd10_diagnoses(self) -> pd.DataFrame:
        """Load ICD-10 diagnoses with descriptions"""
        # Dataset 4: ICD-10 diagnoses
        df = pd.read_csv(self.data_dir / "icd10_diagnoses.csv")
        df['code'] = df['code'].astype(str)
        
        # Update descriptions dictionary
        for _, row in df.iterrows():
            self.descriptions[row['code']] = row['description']
            
        return df
    
    def load_icd10_pcs(self) -> pd.DataFrame:
        """Load ICD-10-PCS procedures"""
        # Dataset 5: ICD-10-PCS procedures
        df = pd.read_csv(self.data_dir / "icd10_pcs.csv")
        df = df[df['valid_flag'] == 1]  # Only valid codes
        df['code'] = df['code'].astype(str)
        
        # Update descriptions
        for _, row in df.iterrows():
            self.descriptions[row['code']] = row['description']
            
        return df
    
    def load_mimic_procedures(self) -> pd.DataFrame:
        """Load MIMIC procedures (both ICD-9 and ICD-10)"""
        # Dataset 6: MIMIC procedures
        df = pd.read_csv(self.data_dir / "mimic_procedures.csv")
        df['icd_code'] = df['icd_code'].astype(str)
        return df
    
    def load_clinical_notes(self) -> pd.DataFrame:
        """Load MIMIC clinical notes"""
        # Dataset 7: Clinical notes
        df = pd.read_csv(self.data_dir / "clinical_notes.csv", sep='\t')
        
        # Clean text data
        df['text'] = df['text'].fillna('')
        df['clean_text'] = df['text'].apply(self.clean_clinical_text)
        
        return df
    
    def clean_clinical_text(self, text: str) -> str:
        """Clean and standardize clinical text"""
        if pd.isna(text) or text == '':
            return ''
        
        # Remove PHI placeholders and clean formatting
        text = re.sub(r'___+', '[REDACTED]', text)
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single
        text = text.strip()
        
        # Remove very short or very long notes
        if len(text) < 100 or len(text) > 8000:
            return ''
            
        return text
    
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
        
        # Add code description pairs
        logger.info("Adding code description training pairs...")
        training_pairs.extend(self.create_description_pairs())
        
        logger.info(f"Created {len(training_pairs)} training pairs")
        return training_pairs
    
    def get_patient_code_mappings(self, datasets: Dict) -> Dict:
        """Map patients to their diagnosis and procedure codes"""
        patient_codes = {}
        
        # Process ICD-9 diagnoses
        for _, row in datasets['icd9_diag'].iterrows():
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
        
        # Process procedures
        if 'mimic_proc' in datasets:
            for _, row in datasets['mimic_proc'].iterrows():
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
        
        return patient_codes
    
    def get_code_description(self, code: str, version: int) -> str:
        """Get description for a code"""
        # Try direct lookup
        if code in self.descriptions:
            return self.descriptions[code]
        
        # Try ICD-9 to ICD-10 mapping
        if version == 9 and code in self.code_mappings:
            icd10_code = self.code_mappings[code]
            if icd10_code in self.descriptions:
                return self.descriptions[icd10_code]
        
        return f"Unknown code: {code}"
    
    def create_training_example(self, text: str, codes_info: Dict, note_type: str) -> Optional[Dict]:
        """Create a single training example"""
        # Format codes for output
        diagnoses = codes_info.get('diagnoses', [])
        procedures = codes_info.get('procedures', [])
        
        if not diagnoses and not procedures:
            return None
        
        # Sort by sequence number
        diagnoses.sort(key=lambda x: x.get('sequence', 999))
        procedures.sort(key=lambda x: x.get('sequence', 999))
        
        # Format output
        output_parts = []
        
        if diagnoses:
            diag_codes = []
            for diag in diagnoses[:10]:  # Limit to top 10
                diag_codes.append(f"{diag['code']}: {diag['description']}")
            output_parts.append(f"DIAGNOSES: {'; '.join(diag_codes)}")
        
        if procedures:
            proc_codes = []
            for proc in procedures[:5]:  # Limit to top 5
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
        """Create training pairs from code descriptions"""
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
        
        return pairs


class MedicalCodingTrainer:
    """Fine-tune Mistral 7B for medical coding"""
    
    def __init__(self, model_name: str = "mistralai/Mistral-7B-v0.1"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        
    def setup_model_and_tokenizer(self):
        """Initialize model and tokenizer with quantization"""
        logger.info("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Add padding token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        logger.info("Loading model with 4-bit quantization...")
        
        # BitsAndBytes config for 4-bit quantization
        quantization_config = bnb.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quantization_config,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        
        # Prepare for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)
        
        # Add LoRA adapters
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        
        self.model = get_peft_model(self.model, lora_config)
        
        logger.info("Model setup complete!")
        logger.info(f"Trainable parameters: {self.model.num_parameters()}")
    
    def format_training_data(self, examples: List[Dict]) -> Dataset:
        """Format training data for the model"""
        
        def format_example(example):
            prompt = f"""<s>[INST] You are a medical coding specialist. Extract the relevant ICD diagnosis and procedure codes from the following clinical text.

Clinical Text:
{example['input_text']}

Please provide the codes in the format: DIAGNOSES: [codes]; PROCEDURES: [codes] [/INST] {example['output_text']}</s>"""
            
            return prompt
        
        formatted_texts = [format_example(ex) for ex in examples]
        
        # Tokenize
        logger.info("Tokenizing training data...")
        tokenized = self.tokenizer(
            formatted_texts,
            truncation=True,
            padding=False,
            max_length=2048,
            return_tensors="pt"
        )
        
        # Create dataset
        dataset = Dataset.from_dict({
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask'],
        })
        
        # Add labels (same as input_ids for causal LM)
        dataset = dataset.map(lambda x: {'labels': x['input_ids']})
        
        return dataset
    
    def train(self, training_examples: List[Dict], output_dir: str = "./medical_coding_model"):
        """Train the model"""
        
        # Format data
        dataset = self.format_training_data(training_examples)
        
        # Split data
        train_size = int(0.9 * len(dataset))
        train_dataset = dataset.select(range(train_size))
        eval_dataset = dataset.select(range(train_size, len(dataset)))
        
        logger.info(f"Training on {len(train_dataset)} examples")
        logger.info(f"Evaluating on {len(eval_dataset)} examples")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            warmup_ratio=0.1,
            max_steps=1000,  # Adjust based on your needs
            learning_rate=2e-4,
            fp16=True,
            logging_steps=25,
            evaluation_strategy="steps",
            eval_steps=100,
            save_steps=200,
            save_total_limit=2,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=False,
            group_by_length=True,
            report_to="none",  # Disable wandb
            run_name=f"medical_coding_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )
        
        # Train
        logger.info("Starting training...")
        trainer.train()
        
        # Save final model
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        logger.info(f"Training complete! Model saved to {output_dir}")
    
    def generate_codes(self, clinical_text: str, max_length: int = 512) -> str:
        """Generate medical codes for given clinical text"""
        prompt = f"""<s>[INST] You are a medical coding specialist. Extract the relevant ICD diagnosis and procedure codes from the following clinical text.

Clinical Text:
{clinical_text}

Please provide the codes in the format: DIAGNOSES: [codes]; PROCEDURES: [codes] [/INST]"""
        
        inputs = self.tokenizer(prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids.to(self.model.device),
                attention_mask=inputs.attention_mask.to(self.model.device),
                max_length=max_length,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract the generated response
        response = generated_text.split("[/INST]")[-1].strip()
        
        return response


def main():
    """Main training pipeline"""
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        logger.error("CUDA not available! This script requires GPU.")
        return
    
    logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Initialize data processor
    processor = MedicalCodingDataProcessor(data_dir="./data")
    
    # Load datasets
    logger.info("Loading all datasets...")
    datasets = processor.load_datasets()
    
    # Create training pairs
    logger.info("Creating training pairs...")
    training_pairs = processor.create_training_pairs(datasets)
    
    # Initialize trainer
    trainer = MedicalCodingTrainer()
    
    # Setup model
    trainer.setup_model_and_tokenizer()
    
    # Train model
    logger.info("Starting training process...")
    trainer.train(training_pairs)
    
    # Test the model
    logger.info("Testing trained model...")
    sample_text = """
    Patient presents with chest pain and shortness of breath. 
    EKG shows ST elevation. Cardiac catheterization performed with 
    stent placement to LAD. Patient diagnosed with acute myocardial infarction.
    """
    
    result = trainer.generate_codes(sample_text)
    logger.info(f"Sample prediction: {result}")
    
    logger.info("Training pipeline complete!")


if __name__ == "__main__":
    # Create data directory structure
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)
    
    print("Medical Coding LLM Training Script")
    print("==================================")
    print()
    print("Required data files in ./data/ directory:")
    print("1. cpt_procedures.csv - Your CPT dataset")
    print("2. icd9_diagnoses.csv - Your ICD-9 diagnoses dataset")
    print("3. icd_crosswalk.csv - Your ICD-9 to ICD-10 crosswalk")
    print("4. icd10_diagnoses.csv - Your ICD-10 diagnoses dataset")
    print("5. icd10_pcs.csv - Your ICD-10-PCS procedures dataset")
    print("6. mimic_procedures.csv - Your MIMIC procedures dataset")
    print("7. clinical_notes.csv - Your clinical notes dataset")
    print()
    print("Make sure all files are properly formatted and run: python train_medical_coding_llm.py")
    
    
main()