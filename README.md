# Stress Level Detection AI - Research Demo

**DISCLAIMER: This is a research demonstration tool, NOT for clinical use or medical diagnosis.**

## Overview

This project implements AI-powered stress level detection from text using natural language processing techniques. It's designed for research and educational purposes to demonstrate how machine learning can be applied to mental health applications.

## Features

- **Text-based stress detection** using emotion classification
- **Multiple model architectures** (BERT, ClinicalBERT, emotion-specific models)
- **Comprehensive evaluation** with clinical metrics
- **Explainability features** (attention maps, SHAP analysis)
- **Uncertainty quantification** for reliable predictions
- **Interactive demo** with Streamlit/Gradio interfaces
- **Privacy protection** with de-identification capabilities

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Stress-Level-Detection-AI.git
cd Stress-Level-Detection-AI

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"
```

### Basic Usage

```python
from src.models.stress_detector import StressDetector

# Initialize detector
detector = StressDetector()

# Predict stress level
text = "I'm feeling overwhelmed with work lately"
result = detector.predict(text)
print(f"Stress Level: {result['stress_level']}")
print(f"Confidence: {result['confidence']}")
```

### Interactive Demo

```bash
# Streamlit demo
streamlit run demo/streamlit_app.py

# Gradio demo
python demo/gradio_app.py
```

## Dataset

The project includes a synthetic stress detection dataset with:
- Text samples with stress level annotations
- Emotion labels (anger, fear, sadness, anxiety, etc.)
- Stress intensity scores (0-10 scale)
- De-identified examples for testing

## Models

### Baseline Models
- **Emotion Classifier**: DistilBERT-based emotion detection
- **Sentiment Analysis**: Traditional sentiment classification

### Advanced Models
- **ClinicalBERT**: Medical domain-specific BERT
- **Multi-task Learning**: Joint emotion and stress prediction
- **Ensemble Methods**: Combining multiple model predictions

## Evaluation Metrics

- **Classification**: AUROC, AUPRC, F1-score, Precision, Recall
- **Calibration**: Brier Score, Expected Calibration Error
- **Clinical Relevance**: Sensitivity, Specificity, PPV, NPV
- **Fairness**: Performance across different demographic groups

## Configuration

Models and training can be configured via YAML files in `configs/`:

```yaml
model:
  name: "clinicalbert"
  max_length: 512
  learning_rate: 2e-5

data:
  batch_size: 16
  train_split: 0.8
  validation_split: 0.1
```

## Training

```bash
# Train a new model
python scripts/train.py --config configs/default.yaml

# Evaluate existing model
python scripts/evaluate.py --model_path models/best_model.pt
```

## API Usage

```bash
# Start FastAPI server
python scripts/serve.py --port 8000

# Make predictions
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "I feel stressed about the upcoming exam"}'
```

## Privacy and Safety

- **De-identification**: Automatic removal of PHI/PII
- **Local processing**: Text processed locally when possible
- **No data storage**: Inputs not stored or logged
- **Research disclaimer**: Clear warnings about limitations

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{stress_detection_ai,
  title={Stress Level Detection AI: A Research Demonstration},
  author={Kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Stress-Level-Detection-AI}
}
```

## Support

For questions or issues:
- Create an issue on GitHub
- Check the documentation
- Review the DISCLAIMER.md for important limitations

---

**Remember: This tool is for research and education only. Always consult healthcare professionals for medical advice.**
# Stress-Level-Detection-AI
