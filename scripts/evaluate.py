#!/usr/bin/env python3
"""Evaluation script for stress detection models."""

import argparse
import logging
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models.stress_detector import StressDetectorFactory
from src.data.dataset import StressDataProcessor, create_data_loaders
from src.train.trainer import MultiTaskLoss
from src.utils.core import set_seed, get_device, load_config
from src.utils.explainability import StressExplainer, UncertaintyQuantifier
from src.train.trainer import StressMetrics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('evaluation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate stress detection model')
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data-path', type=str, default=None,
                       help='Path to test dataset CSV file')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Directory to save evaluation results')
    parser.add_argument('--num-samples', type=int, default=200,
                       help='Number of synthetic test samples to generate')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size for evaluation')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda, mps)')
    parser.add_argument('--plot-results', action='store_true',
                       help='Generate evaluation plots')
    
    return parser.parse_args()


def evaluate_model(model, data_loader, device, criterion=None):
    """Evaluate model on test data."""
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_probabilities = []
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            stress_targets = batch['stress_label'].to(device)
            emotion_targets = batch['emotion_label'].to(device)
            intensity_targets = batch['intensity_score'].to(device)
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            
            # Calculate loss if criterion provided
            if criterion is not None:
                losses = criterion(
                    outputs['stress_logits'],
                    outputs['emotion_logits'],
                    outputs['intensity'],
                    stress_targets,
                    emotion_targets,
                    intensity_targets
                )
                total_loss += losses['total_loss'].item()
            
            # Get predictions
            stress_probs = torch.softmax(outputs['stress_logits'], dim=-1)
            emotion_probs = torch.softmax(outputs['emotion_logits'], dim=-1)
            
            stress_pred = torch.argmax(stress_probs, dim=-1)
            emotion_pred = torch.argmax(emotion_probs, dim=-1)
            
            # Store results
            all_predictions.append({
                'stress_pred': stress_pred.cpu().numpy(),
                'emotion_pred': emotion_pred.cpu().numpy(),
                'intensity_pred': outputs['intensity'].cpu().numpy()
            })
            
            all_targets.append({
                'stress_target': stress_targets.cpu().numpy(),
                'emotion_target': emotion_targets.cpu().numpy(),
                'intensity_target': intensity_targets.cpu().numpy()
            })
            
            all_probabilities.append({
                'stress_prob': stress_probs.cpu().numpy(),
                'emotion_prob': emotion_probs.cpu().numpy()
            })
    
    # Combine all results
    stress_preds = np.concatenate([pred['stress_pred'] for pred in all_predictions])
    emotion_preds = np.concatenate([pred['emotion_pred'] for pred in all_predictions])
    intensity_preds = np.concatenate([pred['intensity_pred'] for pred in all_predictions])
    
    stress_targets = np.concatenate([target['stress_target'] for target in all_targets])
    emotion_targets = np.concatenate([target['emotion_target'] for target in all_targets])
    intensity_targets = np.concatenate([target['intensity_target'] for target in all_targets])
    
    stress_probs = np.concatenate([prob['stress_prob'] for prob in all_probabilities])
    emotion_probs = np.concatenate([prob['emotion_prob'] for prob in all_probabilities])
    
    results = {
        'stress_predictions': stress_preds,
        'emotion_predictions': emotion_preds,
        'intensity_predictions': intensity_preds,
        'stress_targets': stress_targets,
        'emotion_targets': emotion_targets,
        'intensity_targets': intensity_targets,
        'stress_probabilities': stress_probs,
        'emotion_probabilities': emotion_probs,
        'loss': total_loss / len(data_loader) if criterion else None
    }
    
    return results


def generate_evaluation_report(results, model, output_dir, plot_results=False):
    """Generate comprehensive evaluation report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize metrics calculator
    metrics_calculator = StressMetrics()
    
    # Calculate stress classification metrics
    stress_metrics = metrics_calculator.calculate_classification_metrics(
        results['stress_targets'],
        results['stress_predictions'],
        results['stress_probabilities']
    )
    
    # Calculate emotion classification metrics
    emotion_metrics = metrics_calculator.calculate_classification_metrics(
        results['emotion_targets'],
        results['emotion_predictions'],
        results['emotion_probabilities']
    )
    
    # Calculate intensity regression metrics
    intensity_metrics = metrics_calculator.calculate_regression_metrics(
        results['intensity_targets'],
        results['intensity_predictions']
    )
    
    # Create comprehensive report
    report = {
        'model_info': {
            'model_type': type(model).__name__,
            'num_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)
        },
        'stress_classification': stress_metrics,
        'emotion_classification': emotion_metrics,
        'intensity_regression': intensity_metrics,
        'overall_loss': results['loss']
    }
    
    # Save report
    report_path = output_dir / 'evaluation_report.yaml'
    with open(report_path, 'w') as f:
        yaml.dump(report, f, default_flow_style=False, indent=2)
    
    logger.info(f"Evaluation report saved to {report_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    
    print(f"\nStress Classification:")
    print(f"  Accuracy: {stress_metrics['accuracy']:.4f}")
    print(f"  Macro F1: {stress_metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {stress_metrics['weighted_f1']:.4f}")
    
    print(f"\nEmotion Classification:")
    print(f"  Accuracy: {emotion_metrics['accuracy']:.4f}")
    print(f"  Macro F1: {emotion_metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {emotion_metrics['weighted_f1']:.4f}")
    
    print(f"\nIntensity Regression:")
    print(f"  MAE: {intensity_metrics['mae']:.4f}")
    print(f"  RMSE: {intensity_metrics['rmse']:.4f}")
    print(f"  R²: {intensity_metrics['r2']:.4f}")
    
    if results['loss'] is not None:
        print(f"\nOverall Loss: {results['loss']:.4f}")
    
    # Generate plots if requested
    if plot_results:
        logger.info("Generating evaluation plots...")
        
        # Confusion matrices
        metrics_calculator.plot_confusion_matrix(
            stress_metrics['confusion_matrix'],
            ['Low', 'Medium', 'High'],
            save_path=str(output_dir / 'stress_confusion_matrix.png')
        )
        
        metrics_calculator.plot_confusion_matrix(
            emotion_metrics['confusion_matrix'],
            ['Joy', 'Sadness', 'Anger', 'Fear', 'Disgust', 'Surprise'],
            save_path=str(output_dir / 'emotion_confusion_matrix.png')
        )
        
        # Intensity prediction scatter plot
        plt.figure(figsize=(8, 6))
        plt.scatter(results['intensity_targets'], results['intensity_predictions'], alpha=0.6)
        plt.plot([0, 1], [0, 1], 'r--', label='Perfect Prediction')
        plt.xlabel('True Intensity')
        plt.ylabel('Predicted Intensity')
        plt.title('Intensity Prediction Scatter Plot')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / 'intensity_scatter.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Plots saved to {output_dir}")
    
    return report


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Load configuration
    if Path(args.config).exists():
        config = load_config(args.config)
        logger.info(f"Loaded configuration from {args.config}")
    else:
        logger.warning(f"Config file {args.config} not found, using defaults")
        config = {}
    
    # Set device
    if args.device == 'auto':
        device = get_device()
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model_path = Path(args.model_path)
    if not model_path.exists():
        logger.error(f"Model file {model_path} not found")
        return
    
    # Determine model type from config or model path
    model_type = config.get('model', {}).get('name', 'emotion_bert')
    
    logger.info(f"Loading {model_type} model from {model_path}")
    model = StressDetectorFactory.create_model(model_type)
    
    # Load model weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    
    # Create data processor
    data_processor = StressDataProcessor(
        tokenizer=model.tokenizer,
        max_length=config.get('model', {}).get('max_length', 512)
    )
    
    # Load or generate test data
    if args.data_path and Path(args.data_path).exists():
        logger.info(f"Loading test data from {args.data_path}")
        texts, stress_labels, emotion_labels, intensity_scores = data_processor.load_from_csv(args.data_path)
    else:
        logger.info(f"Generating {args.num_samples} synthetic test samples...")
        texts, stress_labels, emotion_labels, intensity_scores = data_processor.create_synthetic_dataset(args.num_samples)
    
    # Create test dataset
    test_dataset = data_processor.create_data_splits(
        texts, stress_labels, emotion_labels, intensity_scores,
        train_ratio=0.0, val_ratio=0.0, test_ratio=1.0,
        random_state=args.seed
    )['test']
    
    # Create test data loader
    from torch.utils.data import DataLoader
    test_loader = DataLoader(
        data_processor.create_dataset(*test_dataset),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2
    )
    
    # Create loss function for evaluation
    criterion = MultiTaskLoss(
        stress_weight=config.get('training', {}).get('stress_weight', 1.0),
        emotion_weight=config.get('training', {}).get('emotion_weight', 0.5),
        intensity_weight=config.get('training', {}).get('intensity_weight', 0.3)
    )
    
    # Evaluate model
    logger.info("Starting evaluation...")
    results = evaluate_model(model, test_loader, device, criterion)
    
    # Generate evaluation report
    report = generate_evaluation_report(results, model, output_dir, args.plot_results)
    
    logger.info(f"Evaluation completed. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
