#!/usr/bin/env python3
"""Training script for stress detection models."""

import argparse
import logging
import sys
from pathlib import Path
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models.stress_detector import StressDetectorFactory
from src.data.dataset import StressDataProcessor, create_data_loaders
from src.train.trainer import Trainer, MultiTaskLoss
from src.utils.core import set_seed, get_device, load_config, create_directories
from src.utils.privacy import PrivacyProtector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train stress detection model')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--model-type', type=str, default='emotion_bert',
                       choices=['emotion_bert', 'clinical_bert'],
                       help='Type of model to train')
    parser.add_argument('--data-path', type=str, default=None,
                       help='Path to dataset CSV file')
    parser.add_argument('--output-dir', type=str, default='models',
                       help='Directory to save trained models')
    parser.add_argument('--num-samples', type=int, default=1000,
                       help='Number of synthetic samples to generate')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size for training')
    parser.add_argument('--learning-rate', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--num-epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda, mps)')
    
    return parser.parse_args()


def main():
    """Main training function."""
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
    
    # Override config with command line arguments
    config.update({
        'model': {'name': args.model_type},
        'training': {
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'num_epochs': args.num_epochs
        },
        'data': {'num_samples': args.num_samples},
        'paths': {'model_dir': args.output_dir}
    })
    
    # Set device
    if args.device == 'auto':
        device = get_device()
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    create_directories(output_dir)
    
    # Initialize privacy protector
    privacy_protector = PrivacyProtector(enable_presidio=True)
    
    # Create model
    logger.info(f"Creating {args.model_type} model...")
    model = StressDetectorFactory.create_model(args.model_type)
    model.to(device)
    
    # Create data processor
    data_processor = StressDataProcessor(
        tokenizer=model.tokenizer,
        max_length=config.get('model', {}).get('max_length', 512)
    )
    
    # Load or generate data
    if args.data_path and Path(args.data_path).exists():
        logger.info(f"Loading data from {args.data_path}")
        texts, stress_labels, emotion_labels, intensity_scores = data_processor.load_from_csv(args.data_path)
    else:
        logger.info(f"Generating {args.num_samples} synthetic samples...")
        texts, stress_labels, emotion_labels, intensity_scores = data_processor.create_synthetic_dataset(args.num_samples)
    
    # Create data splits
    splits = data_processor.create_data_splits(
        texts, stress_labels, emotion_labels, intensity_scores,
        train_ratio=config.get('data', {}).get('train_ratio', 0.8),
        val_ratio=config.get('data', {}).get('val_ratio', 0.1),
        test_ratio=config.get('data', {}).get('test_ratio', 0.1),
        random_state=args.seed
    )
    
    # Create data loaders
    data_loaders = create_data_loaders(
        splits=splits,
        tokenizer=model.tokenizer,
        batch_size=args.batch_size,
        max_length=config.get('model', {}).get('max_length', 512),
        num_workers=2
    )
    
    # Create loss function
    criterion = MultiTaskLoss(
        stress_weight=config.get('training', {}).get('stress_weight', 1.0),
        emotion_weight=config.get('training', {}).get('emotion_weight', 0.5),
        intensity_weight=config.get('training', {}).get('intensity_weight', 0.3)
    )
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=config.get('training', {}).get('weight_decay', 0.01)
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=data_loaders['train'],
        val_loader=data_loaders['val'],
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        save_dir=str(output_dir)
    )
    
    # Train model
    logger.info("Starting training...")
    trainer.train(
        num_epochs=args.num_epochs,
        save_best=True
    )
    
    # Save final configuration
    config['training']['completed'] = True
    config['model']['trained'] = True
    config['paths']['output_dir'] = str(output_dir)
    
    config_path = output_dir / 'training_config.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    
    logger.info(f"Training completed. Model saved to {output_dir}")
    logger.info(f"Configuration saved to {config_path}")


if __name__ == "__main__":
    main()
