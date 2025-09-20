#!/usr/bin/env python3
"""
Model Training Script for Code Complexity Analysis
Trains a scikit-learn model to predict code complexity scores
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any
import pickle
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from analyzer import ComplexityAnalyzer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_sample_code_data(data_dir: Path) -> List[Dict[str, Any]]:
    """Load sample code data for training"""
    
    code_samples = []
    
    # Load good examples (low complexity)
    good_examples_dir = data_dir / "good_examples"
    if good_examples_dir.exists():
        for file_path in good_examples_dir.glob("*.py"):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    code = f.read()
                    code_samples.append({
                        'code': code,
                        'complexity_label': 0.2,  # Low complexity
                        'file_path': str(file_path),
                        'category': 'good'
                    })
            except Exception as e:
                logger.warning(f"Failed to load {file_path}: {e}")
    
    # Load bad examples (high complexity)
    bad_examples_dir = data_dir / "bad_examples"
    if bad_examples_dir.exists():
        for file_path in bad_examples_dir.glob("*.py"):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    code = f.read()
                    code_samples.append({
                        'code': code,
                        'complexity_label': 0.8,  # High complexity
                        'file_path': str(file_path),
                        'category': 'bad'
                    })
            except Exception as e:
                logger.warning(f"Failed to load {file_path}: {e}")
    
    # If no files found, generate synthetic data
    if not code_samples:
        logger.info("No sample files found, generating synthetic training data...")
        code_samples = generate_synthetic_training_data()
    
    logger.info(f"Loaded {len(code_samples)} code samples for training")
    return code_samples


def generate_synthetic_training_data() -> List[Dict[str, Any]]:
    """Generate synthetic training data when no sample files are available"""
    
    synthetic_samples = []
    
    # Simple, clean code examples (low complexity)
    simple_examples = [
        '''def add_numbers(a, b):
    """Add two numbers together."""
    return a + b

def multiply(x, y):
    """Multiply two numbers."""
    return x * y
''',
        '''class Calculator:
    """Simple calculator class."""
    
    def add(self, a, b):
        return a + b
    
    def subtract(self, a, b):
        return a - b
''',
        '''def greet(name):
    """Greet a person by name."""
    if name:
        return f"Hello, {name}!"
    return "Hello, World!"
''',
        '''def is_even(number):
    """Check if a number is even."""
    return number % 2 == 0

def filter_even_numbers(numbers):
    """Filter even numbers from a list."""
    return [n for n in numbers if is_even(n)]
''',
    ]
    
    # Complex, nested code examples (high complexity)
    complex_examples = [
        '''def complex_nested_function(data, config, options=None):
    """Overly complex function with deep nesting."""
    results = []
    if data:
        for item in data:
            if item.get('active', False):
                if config.get('process_active', True):
                    for sub_item in item.get('sub_items', []):
                        if sub_item.get('valid', False):
                            if options and options.get('include_sub', False):
                                for nested in sub_item.get('nested', []):
                                    if nested.get('score', 0) > config.get('min_score', 50):
                                        if nested.get('category') in config.get('allowed_categories', []):
                                            processed = {}
                                            for key, value in nested.items():
                                                if key.startswith('data_'):
                                                    if isinstance(value, dict):
                                                        for sub_key, sub_value in value.items():
                                                            if sub_key in config.get('required_fields', []):
                                                                processed[f"{key}_{sub_key}"] = sub_value
                                            if processed:
                                                results.append(processed)
    return results
''',
        '''class OverlyComplexClass:
    """Class with too many responsibilities and complex methods."""
    
    def __init__(self, config):
        self.config = config
        self.cache = {}
        self.processors = {}
        self.validators = {}
        self.transformers = {}
        self.handlers = {}
    
    def process_complex_data(self, data, mode='default'):
        """Overly complex processing method."""
        if mode == 'advanced':
            if data.get('type') == 'complex':
                if self.config.get('enable_advanced', False):
                    for processor_name, processor in self.processors.items():
                        if processor.get('enabled', False):
                            try:
                                temp_result = processor['func'](data)
                                if temp_result:
                                    for validator_name, validator in self.validators.items():
                                        if validator.get('strict', False):
                                            validation_result = validator['func'](temp_result)
                                            if not validation_result.get('valid', False):
                                                for handler_name, handler in self.handlers.items():
                                                    if handler.get('auto_fix', False):
                                                        fixed_result = handler['func'](temp_result, validation_result)
                                                        if fixed_result.get('success', False):
                                                            return fixed_result.get('data')
                                return temp_result
                            except Exception as e:
                                for error_handler in self.handlers.values():
                                    if error_handler.get('handle_errors', False):
                                        try:
                                            error_result = error_handler['func'](e, data)
                                            if error_result.get('recovered', False):
                                                return error_result.get('data')
                                        except:
                                            continue
                                raise e
        return None
''',
        '''def mega_function_with_everything(input_data, settings, cache, logger, validator, transformer, processor):
    """Function that tries to do everything - anti-pattern example."""
    try:
        if not input_data:
            logger.error("No input data provided")
            return None
        
        # Validation phase
        validation_errors = []
        for field, rules in settings.get('validation_rules', {}).items():
            if field in input_data:
                value = input_data[field]
                for rule_name, rule_config in rules.items():
                    if rule_name == 'required' and rule_config and not value:
                        validation_errors.append(f"Field {field} is required")
                    elif rule_name == 'type' and not isinstance(value, rule_config):
                        validation_errors.append(f"Field {field} must be of type {rule_config}")
                    elif rule_name == 'range' and isinstance(value, (int, float)):
                        min_val, max_val = rule_config
                        if not (min_val <= value <= max_val):
                            validation_errors.append(f"Field {field} must be between {min_val} and {max_val}")
        
        if validation_errors:
            logger.error(f"Validation failed: {validation_errors}")
            return {'errors': validation_errors}
        
        # Transformation phase
        transformed_data = {}
        for field, value in input_data.items():
            transform_rules = settings.get('transform_rules', {}).get(field, [])
            current_value = value
            for transform in transform_rules:
                if transform['type'] == 'normalize':
                    if isinstance(current_value, str):
                        current_value = current_value.strip().lower()
                elif transform['type'] == 'scale':
                    if isinstance(current_value, (int, float)):
                        current_value = current_value * transform.get('factor', 1.0)
                elif transform['type'] == 'format':
                    current_value = transform['format'].format(current_value)
            transformed_data[field] = current_value
        
        # Processing phase with multiple sub-processors
        processed_results = {}
        for processor_name, processor_config in settings.get('processors', {}).items():
            if processor_config.get('enabled', True):
                processor_input = {}
                for input_field in processor_config.get('input_fields', []):
                    if input_field in transformed_data:
                        processor_input[input_field] = transformed_data[input_field]
                
                processor_result = None
                if processor_name == 'aggregator':
                    # Complex aggregation logic
                    aggregation_results = {}
                    for agg_field, agg_config in processor_config.get('aggregations', {}).items():
                        if agg_field in processor_input:
                            values = processor_input[agg_field] if isinstance(processor_input[agg_field], list) else [processor_input[agg_field]]
                            if agg_config['type'] == 'sum':
                                aggregation_results[agg_field] = sum(values)
                            elif agg_config['type'] == 'avg':
                                aggregation_results[agg_field] = sum(values) / len(values) if values else 0
                            elif agg_config['type'] == 'max':
                                aggregation_results[agg_field] = max(values) if values else None
                    processor_result = aggregation_results
                
                elif processor_name == 'enricher':
                    # Data enrichment logic
                    enriched_data = processor_input.copy()
                    for enrich_rule in processor_config.get('enrichment_rules', []):
                        if enrich_rule['condition_field'] in enriched_data:
                            condition_value = enriched_data[enrich_rule['condition_field']]
                            if condition_value == enrich_rule.get('condition_value'):
                                for target_field, target_value in enrich_rule.get('additions', {}).items():
                                    enriched_data[target_field] = target_value
                    processor_result = enriched_data
                
                processed_results[processor_name] = processor_result
        
        # Final output assembly
        final_result = {
            'original_data': input_data,
            'transformed_data': transformed_data,
            'processed_results': processed_results,
            'metadata': {
                'processing_time': 'unknown',
                'version': settings.get('version', '1.0'),
                'processor_count': len(settings.get('processors', {}))
            }
        }
        
        return final_result
        
    except Exception as e:
        logger.error(f"Processing failed: {str(e)}")
        return {'error': str(e), 'success': False}
''',
    ]
    
    # Add simple examples (low complexity)
    for i, code in enumerate(simple_examples):
        synthetic_samples.append({
            'code': code,
            'complexity_label': 0.1 + (i * 0.05),  # 0.1 to 0.25
            'file_path': f'synthetic_simple_{i}.py',
            'category': 'good'
        })
    
    # Add complex examples (high complexity)
    for i, code in enumerate(complex_examples):
        synthetic_samples.append({
            'code': code,
            'complexity_label': 0.7 + (i * 0.05),  # 0.7 to 0.85
            'file_path': f'synthetic_complex_{i}.py',
            'category': 'bad'
        })
    
    # Add medium complexity examples
    medium_examples = [
        '''def process_user_data(users, filters=None):
    """Process user data with optional filtering."""
    if not users:
        return []
    
    filtered_users = []
    for user in users:
        if filters:
            include_user = True
            for filter_key, filter_value in filters.items():
                if user.get(filter_key) != filter_value:
                    include_user = False
                    break
            if include_user:
                filtered_users.append(user)
        else:
            filtered_users.append(user)
    
    return filtered_users
''',
        '''class DataProcessor:
    """Processes data with configurable options."""
    
    def __init__(self, config):
        self.config = config
        self.cache = {}
    
    def process(self, data):
        """Process data according to configuration."""
        if not data:
            return None
        
        result = {}
        for key, value in data.items():
            if key in self.config.get('allowed_fields', []):
                processed_value = self._process_value(value, key)
                if processed_value is not None:
                    result[key] = processed_value
        
        return result
    
    def _process_value(self, value, key):
        """Process individual value."""
        if isinstance(value, str):
            return value.strip().lower()
        elif isinstance(value, (int, float)):
            return value * self.config.get('scale_factor', 1.0)
        else:
            return value
''',
    ]
    
    for i, code in enumerate(medium_examples):
        synthetic_samples.append({
            'code': code,
            'complexity_label': 0.4 + (i * 0.1),  # 0.4 to 0.6
            'file_path': f'synthetic_medium_{i}.py',
            'category': 'medium'
        })
    
    logger.info(f"Generated {len(synthetic_samples)} synthetic training samples")
    return synthetic_samples


def extract_features_and_labels(code_samples: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Extract ML features and labels from code samples"""
    
    analyzer = ComplexityAnalyzer()
    features = []
    labels = []
    
    logger.info("Extracting features from code samples...")
    
    for i, sample in enumerate(code_samples):
        try:
            # Extract features using ComplexityAnalyzer
            feature_vector = analyzer.extract_features(sample['code'], 'python')
            features.append(feature_vector)
            labels.append(sample['complexity_label'])
            
            if i % 10 == 0:
                logger.info(f"Processed {i}/{len(code_samples)} samples")
                
        except Exception as e:
            logger.warning(f"Failed to extract features from sample {i}: {e}")
            continue
    
    logger.info(f"Extracted features from {len(features)} samples")
    
    return np.array(features), np.array(labels)


def train_complexity_model(
    data_dir: Path,
    output_path: Path,
    model_type: str = "random_forest"
) -> Path:
    """Train the complexity scoring model"""
    
    logger.info(f"Training complexity model: {model_type}")
    
    # Load training data
    code_samples = load_sample_code_data(data_dir)
    
    if len(code_samples) < 5:
        raise ValueError("Not enough training samples. Need at least 5 samples.")
    
    # Extract features and labels
    X, y = extract_features_and_labels(code_samples)
    
    if len(X) == 0:
        raise ValueError("No valid features extracted from training data")
    
    logger.info(f"Training with {len(X)} samples, {X.shape[1]} features")
    logger.info(f"Label distribution: min={y.min():.3f}, max={y.max():.3f}, mean={y.mean():.3f}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    if model_type == "random_forest":
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    logger.info("Training model...")
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    
    logger.info(f"Training RMSE: {train_rmse:.4f}, R²: {train_r2:.4f}")
    logger.info(f"Testing RMSE: {test_rmse:.4f}, R²: {test_r2:.4f}")
    
    # Cross-validation
    if len(X) >= 10:  # Only if we have enough samples
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=min(5, len(X_train)), scoring='r2')
        logger.info(f"Cross-validation R² score: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    # Feature importance
    if hasattr(model, 'feature_importances_'):
        feature_importance = model.feature_importances_
        logger.info("Top 5 most important features:")
        top_features = np.argsort(feature_importance)[-5:][::-1]
        for i, feature_idx in enumerate(top_features):
            logger.info(f"  {i+1}. Feature {feature_idx}: {feature_importance[feature_idx]:.4f}")
    
    # Create model pipeline with scaler
    from sklearn.pipeline import Pipeline
    
    model_pipeline = Pipeline([
        ('scaler', scaler),
        ('model', model)
    ])
    
    # Save model
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_pipeline, output_path)
    
    # Save training metadata
    metadata = {
        'model_type': model_type,
        'training_samples': len(X),
        'features': X.shape[1],
        'train_rmse': float(train_rmse),
        'test_rmse': float(test_rmse),
        'train_r2': float(train_r2),
        'test_r2': float(test_r2),
        'feature_names': [f'feature_{i}' for i in range(X.shape[1])],
        'label_stats': {
            'min': float(y.min()),
            'max': float(y.max()),
            'mean': float(y.mean()),
            'std': float(y.std())
        }
    }
    
    metadata_path = output_path.with_suffix('.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Model saved to: {output_path}")
    logger.info(f"Metadata saved to: {metadata_path}")
    
    return output_path


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="Train code complexity model")
    parser.add_argument("--data-dir", type=Path, default="data/sample_code",
                       help="Directory containing training code samples")
    parser.add_argument("--output-dir", type=Path, default="models",
                       help="Directory to save trained model")
    parser.add_argument("--model-type", default="random_forest",
                       choices=["random_forest"],
                       help="Type of model to train")
    parser.add_argument("--model-name", default="complexity_model.pkl",
                       help="Name of the output model file")
    
    args = parser.parse_args()
    
    try:
        # Ensure directories exist
        args.data_dir.mkdir(parents=True, exist_ok=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = args.output_dir / args.model_name
        
        # Train model
        model_path = train_complexity_model(
            data_dir=args.data_dir,
            output_path=output_path,
            model_type=args.model_type
        )
        
        logger.info(f"✅ Training completed successfully!")
        logger.info(f"Model saved to: {model_path}")
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
