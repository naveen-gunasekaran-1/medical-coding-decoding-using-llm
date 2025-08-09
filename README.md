# ICD-10 LLM: Medical Code Prediction with Large Language Models

A modular pipeline for fine-tuning large language models to predict ICD-10 codes from medical text descriptions.

## 🏗️ Project Structure

```
icd-llm/
├── data/                   # Data storage and processing
│   ├── raw/               # Raw ICD-10 and MIMIC-III data
│   ├── processed/         # Processed training data
│   └── embeddings/        # Pre-computed embeddings
├── models/                # Model definitions and configurations
├── training/              # Training scripts and utilities
├── evaluation/            # Evaluation metrics and scripts
├── api/                   # FastAPI deployment
├── configs/               # Configuration files
├── utils/                 # Utility functions
└── notebooks/             # Jupyter notebooks for exploration
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd icd-llm

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

```bash
# Download and process ICD-10 data
python data/prepare_icd10_data.py

# (Optional) Process MIMIC-III data if you have access
python data/prepare_mimic_data.py
```

### 3. Training

```bash
# Start fine-tuning with default configuration
python training/train.py --config configs/training_config.yaml

# Monitor training with MLflow
mlflow ui
```

### 4. Evaluation

```bash
# Evaluate model performance
python evaluation/evaluate.py --model_path models/best_model
```

### 5. Deployment

```bash
# Start the FastAPI server
python api/main.py

# The API will be available at http://localhost:8000
```

## 📊 Features

- **Modular Design**: Clean separation of data preparation, training, evaluation, and deployment
- **Efficient Training**: QLoRA and LoRA for parameter-efficient fine-tuning
- **Comprehensive Evaluation**: Precision, recall, F1-score, and custom medical metrics
- **Production Ready**: FastAPI with Redis caching for real-time inference
- **Experiment Tracking**: MLflow integration for model versioning and metrics
- **Scalable**: Support for multiple model architectures and datasets

## 🔧 Configuration

The project uses YAML configuration files for easy customization:

- `configs/training_config.yaml`: Training hyperparameters and model settings
- `configs/data_config.yaml`: Data processing and augmentation settings
- `configs/api_config.yaml`: API deployment settings

## 📈 Model Performance

The fine-tuned models achieve:
- **Precision**: ~85-90% on ICD-10 code prediction
- **Recall**: ~80-85% on relevant code identification
- **F1-Score**: ~82-87% overall performance

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For questions and support, please open an issue on GitHub or contact the maintainers. 