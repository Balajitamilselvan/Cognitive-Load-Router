"""
Train Difficulty Classifier
Trains the ML model for predicting query difficulty tier
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import lightgbm as lgb

# Add parent to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


class DifficultyModelTrainer:
    """
    Trains LightGBM classifier for difficulty prediction
    
    Features used:
    - token_count, word_count, char_count
    - avg_word_length, sentence_count
    - question_depth
    - has_code, has_math, has_list_request
    - has_comparison, has_explanation, has_reasoning
    - domain_keywords count, detected_domains count
    """
    
    FEATURE_COLUMNS = [
        "token_count", "word_count", "char_count",
        "avg_word_length", "sentence_count", "question_depth",
        "has_code", "has_math", "has_list_request",
        "has_comparison", "has_explanation", "has_reasoning"
    ]
    
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.feature_importance = {}
    
    def load_data(self, data_path: str) -> pd.DataFrame:
        """Load training data from file"""
        path = Path(data_path)
        
        if path.suffix == ".csv":
            df = pd.read_csv(path)
        elif path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_json(path)
        
        print(f"Loaded {len(df)} samples from {data_path}")
        print(f"Label distribution:\n{df['label'].value_counts()}")
        
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare feature matrix and label vector"""
        # Ensure all feature columns exist
        for col in self.FEATURE_COLUMNS:
            if col not in df.columns:
                if col.startswith("has_"):
                    df[col] = False
                else:
                    df[col] = 0
        
        # Convert boolean columns
        for col in self.FEATURE_COLUMNS:
            if col.startswith("has_"):
                df[col] = df[col].astype(int)
        
        # Add derived features
        df["keyword_count"] = df.get("domain_keywords", [[]]).apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )
        df["domain_count"] = df.get("detected_domains", [[]]).apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )
        
        # Feature columns with derived
        feature_cols = self.FEATURE_COLUMNS + ["keyword_count", "domain_count"]
        
        X = df[feature_cols].values.astype(np.float32)
        y = self.label_encoder.fit_transform(df["label"])
        
        # Handle any NaN values
        X = np.nan_to_num(X, nan=0.0)
        
        return X, y
    
    def train(
        self,
        data_path: str,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Train the difficulty classifier
        
        Returns:
            Dictionary with training results and metrics
        """
        # Load and prepare data
        df = self.load_data(data_path)
        X, y = self.prepare_features(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nTraining set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Create LightGBM dataset
        train_data = lgb.Dataset(X_train_scaled, label=y_train)
        valid_data = lgb.Dataset(X_test_scaled, label=y_test, reference=train_data)
        
        # LightGBM parameters
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "seed": random_state
        }
        
        # Train model
        print("\nTraining LightGBM classifier...")
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=200,
            valid_sets=[train_data, valid_data],
            valid_names=["train", "valid"],
            callbacks=[
                lgb.early_stopping(stopping_rounds=20),
                lgb.log_evaluation(period=50)
            ]
        )
        
        # Evaluate
        y_pred = np.argmax(self.model.predict(X_test_scaled), axis=1)
        
        # Get class names
        class_names = self.label_encoder.classes_
        
        print("\n" + "="*50)
        print("Classification Report:")
        print("="*50)
        report = classification_report(y_test, y_pred, target_names=class_names)
        print(report)
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(pd.DataFrame(cm, index=class_names, columns=class_names))
        
        # Feature importance
        feature_cols = self.FEATURE_COLUMNS + ["keyword_count", "domain_count"]
        importance = self.model.feature_importance(importance_type='gain')
        self.feature_importance = dict(zip(feature_cols, importance))
        
        print("\nFeature Importance:")
        for feat, imp in sorted(self.feature_importance.items(), key=lambda x: -x[1]):
            print(f"  {feat}: {imp:.2f}")
        
        # Cross-validation
        print("\nCross-validation (5-fold)...")
        # We need to use sklearn wrapper for cross_val
        from sklearn.base import BaseEstimator, ClassifierMixin
        
        class LGBMWrapper(BaseEstimator, ClassifierMixin):
            def __init__(self, params, n_estimators=100):
                self.params = params
                self.n_estimators = n_estimators
                self.model_ = None
            
            def fit(self, X, y):
                train_data = lgb.Dataset(X, label=y)
                self.model_ = lgb.train(
                    self.params,
                    train_data,
                    num_boost_round=self.n_estimators
                )
                return self
            
            def predict(self, X):
                return np.argmax(self.model_.predict(X), axis=1)
        
        X_scaled = self.scaler.fit_transform(X)
        cv_model = LGBMWrapper(params, n_estimators=100)
        cv_scores = cross_val_score(cv_model, X_scaled, y, cv=5, scoring='accuracy')
        print(f"CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
        
        # Compile results
        results = {
            "accuracy": float((y_pred == y_test).mean()),
            "cv_accuracy": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "feature_importance": self.feature_importance,
            "classes": list(class_names),
            "confusion_matrix": cm.tolist()
        }
        
        return results
    
    def save(self, output_path: str, results: Dict[str, Any] = None):
        """Save trained model and artifacts"""
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        with open(output_path, 'wb') as f:
            pickle.dump({
                "model": self.model,
                "label_encoder": self.label_encoder,
                "scaler": self.scaler,
                "feature_columns": self.FEATURE_COLUMNS + ["keyword_count", "domain_count"],
                "feature_importance": self.feature_importance
            }, f)
        
        print(f"\nModel saved to {output_path}")
        
        # Save results
        if results:
            results_path = output.parent / "training_results.json"
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"Results saved to {results_path}")


def main():
    """CLI for model training"""
    parser = argparse.ArgumentParser(description="Train difficulty classifier for CLR")
    parser.add_argument("--data", "-d", default="training/data/train.json",
                        help="Path to training data")
    parser.add_argument("--output", "-o", default="models/difficulty_model.pkl",
                        help="Output model path")
    parser.add_argument("--test-size", "-t", type=float, default=0.2,
                        help="Test set proportion")
    parser.add_argument("--seed", "-s", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    trainer = DifficultyModelTrainer()
    results = trainer.train(
        data_path=args.data,
        test_size=args.test_size,
        random_state=args.seed
    )
    trainer.save(args.output, results)


if __name__ == "__main__":
    main()
