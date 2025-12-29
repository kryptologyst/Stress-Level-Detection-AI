#!/usr/bin/env python3
"""Command line interface for stress detection."""

import argparse
import logging
import sys
from pathlib import Path
import torch
import json

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models.stress_detector import StressDetectorFactory
from src.utils.core import set_seed, get_device
from src.utils.privacy import PrivacyProtector, validate_input_safety

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Stress Detection CLI')
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Predict stress level from text')
    predict_parser.add_argument('--text', type=str, required=True,
                               help='Text to analyze')
    predict_parser.add_argument('--model-type', type=str, default='emotion_bert',
                               choices=['emotion_bert', 'clinical_bert'],
                               help='Model type to use')
    predict_parser.add_argument('--model-path', type=str, default=None,
                               help='Path to trained model')
    predict_parser.add_argument('--output', type=str, default='json',
                               choices=['json', 'text', 'csv'],
                               help='Output format')
    predict_parser.add_argument('--deid', action='store_true',
                               help='Enable de-identification')
    
    # Batch predict command
    batch_parser = subparsers.add_parser('batch', help='Batch prediction from file')
    batch_parser.add_argument('--input-file', type=str, required=True,
                             help='Input file with texts (one per line)')
    batch_parser.add_argument('--output-file', type=str, required=True,
                             help='Output file for results')
    batch_parser.add_argument('--model-type', type=str, default='emotion_bert',
                             choices=['emotion_bert', 'clinical_bert'],
                             help='Model type to use')
    batch_parser.add_argument('--model-path', type=str, default=None,
                             help='Path to trained model')
    batch_parser.add_argument('--deid', action='store_true',
                             help='Enable de-identification')
    
    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Interactive mode')
    interactive_parser.add_argument('--model-type', type=str, default='emotion_bert',
                                   choices=['emotion_bert', 'clinical_bert'],
                                   help='Model type to use')
    interactive_parser.add_argument('--model-path', type=str, default=None,
                                   help='Path to trained model')
    interactive_parser.add_argument('--deid', action='store_true',
                                   help='Enable de-identification')
    
    return parser.parse_args()


def load_model(model_type: str, model_path: str = None):
    """Load stress detection model."""
    try:
        device = get_device()
        model = StressDetectorFactory.create_model(model_type)
        
        if model_path and Path(model_path).exists():
            model.load_state_dict(torch.load(model_path, map_location=device))
            logger.info(f"Loaded trained model from {model_path}")
        
        model.to(device)
        return model, device
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return None, None


def predict_single(model, text: str, privacy_protector: PrivacyProtector = None, deid: bool = False):
    """Predict stress level for single text."""
    if privacy_protector is None:
        privacy_protector = PrivacyProtector(enable_presidio=deid)
    
    # Validate input safety
    if deid:
        safety_result = validate_input_safety(text, privacy_protector)
        if not safety_result['is_safe']:
            logger.warning(f"Detected PHI: {list(safety_result['detected_phi'].keys())}")
            text = safety_result['safe_text']
    
    # Make prediction
    prediction = model.predict(text)
    
    return {
        'text': text,
        'stress_level': prediction.stress_level,
        'confidence': prediction.confidence,
        'emotion': prediction.emotion,
        'emotion_confidence': prediction.emotion_confidence,
        'intensity_score': prediction.intensity_score,
        'uncertainty': prediction.uncertainty
    }


def format_output(result: dict, format_type: str) -> str:
    """Format prediction result for output."""
    if format_type == 'json':
        return json.dumps(result, indent=2)
    elif format_type == 'csv':
        return f"{result['stress_level']},{result['confidence']:.3f},{result['emotion']},{result['intensity_score']:.1f}"
    else:  # text
        return f"""Stress Level: {result['stress_level'].upper()}
Confidence: {result['confidence']:.2%}
Emotion: {result['emotion'].title()}
Emotion Confidence: {result['emotion_confidence']:.2%}
Intensity Score: {result['intensity_score']:.1f}/10
Uncertainty: {result['uncertainty']:.3f if result['uncertainty'] else 'N/A'}"""


def main():
    """Main CLI function."""
    args = parse_args()
    
    if not args.command:
        print("Please specify a command. Use --help for more information.")
        return
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Load model
    model_type = getattr(args, 'model_type', 'emotion_bert')
    model_path = getattr(args, 'model_path', None)
    
    model, device = load_model(model_type, model_path)
    if model is None:
        logger.error("Failed to load model")
        return
    
    # Initialize privacy protector
    deid = getattr(args, 'deid', False)
    privacy_protector = PrivacyProtector(enable_presidio=deid)
    
    if args.command == 'predict':
        # Single prediction
        result = predict_single(model, args.text, privacy_protector, deid)
        output = format_output(result, args.output)
        print(output)
        
    elif args.command == 'batch':
        # Batch prediction
        input_file = Path(args.input_file)
        output_file = Path(args.output_file)
        
        if not input_file.exists():
            logger.error(f"Input file {input_file} not found")
            return
        
        results = []
        with open(input_file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        logger.info(f"Processing {len(texts)} texts...")
        
        for text in texts:
            try:
                result = predict_single(model, text, privacy_protector, deid)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing text: {e}")
                results.append({
                    'text': text,
                    'error': str(e)
                })
        
        # Save results
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_file}")
        
    elif args.command == 'interactive':
        # Interactive mode
        print("Stress Detection Interactive Mode")
        print("Type 'exit' to quit, 'help' for commands")
        print("-" * 50)
        
        while True:
            try:
                user_input = input("\nEnter text: ").strip()
                
                if user_input.lower() == 'exit':
                    break
                elif user_input.lower() == 'help':
                    print("Commands:")
                    print("  exit - Quit the program")
                    print("  help - Show this help")
                    print("  Any other text - Analyze for stress level")
                    continue
                elif not user_input:
                    continue
                
                result = predict_single(model, user_input, privacy_protector, deid)
                output = format_output(result, 'text')
                print(f"\n{output}")
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                logger.error(f"Error: {e}")


if __name__ == "__main__":
    main()
