"""
Retrain Router
Scheduled retraining script for production use
"""

import argparse
import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import shutil

# Add parent to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.build_dataset import DatasetBuilder
from training.train_difficulty import DifficultyModelTrainer


class RouterRetrainer:
    """
    Handles scheduled retraining of the difficulty classifier
    
    Workflow:
    1. Export new training samples from database
    2. Combine with existing synthetic/public data
    3. Train new model
    4. Validate against holdout set
    5. If improved, deploy new model
    6. Archive old model
    """
    
    def __init__(
        self,
        models_dir: str = "models",
        training_dir: str = "training/data",
        min_improvement: float = 0.01  # 1% minimum improvement to deploy
    ):
        self.models_dir = Path(models_dir)
        self.training_dir = Path(training_dir)
        self.min_improvement = min_improvement
        
        # Ensure directories exist
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.training_dir.mkdir(parents=True, exist_ok=True)
        (self.models_dir / "archive").mkdir(exist_ok=True)
    
    async def export_production_samples(self, min_samples: int = 100) -> int:
        """Export training samples from production database"""
        from backend.db.session import get_async_session
        from backend.db import crud
        
        async with get_async_session() as db:
            samples = await crud.get_training_samples(
                db, unused_only=True, limit=10000
            )
            
            if len(samples) < min_samples:
                print(f"Not enough new samples ({len(samples)} < {min_samples})")
                return 0
            
            # Convert to training format
            data = []
            for sample in samples:
                data.append({
                    "query": sample.query_text,
                    "label": sample.label.value,
                    "source": sample.source,
                    "features": sample.features
                })
            
            # Save to file
            output_path = self.training_dir / "production_samples.json"
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
            
            # Mark as used
            sample_ids = [s.id for s in samples]
            await crud.mark_samples_as_used(db, sample_ids)
            
            print(f"Exported {len(samples)} production samples")
            return len(samples)
    
    def build_combined_dataset(self) -> str:
        """Build combined dataset from all sources"""
        builder = DatasetBuilder()
        
        # Generate fresh synthetic data
        builder.generate_synthetic(num_samples_per_tier=100)
        
        # Add production data if available
        prod_path = self.training_dir / "production_samples.json"
        if prod_path.exists():
            try:
                with open(prod_path) as f:
                    prod_data = json.load(f)
                
                for item in prod_data:
                    from training.build_dataset import TrainingSample
                    builder.samples.append(TrainingSample(
                        query=item["query"],
                        label=item["label"],
                        source=item.get("source", "production"),
                        features=item.get("features")
                    ))
                
                print(f"Added {len(prod_data)} production samples")
            except Exception as e:
                print(f"Error loading production samples: {e}")
        
        # Extract features for new samples
        builder.extract_features()
        
        # Save combined dataset
        output_path = self.training_dir / "combined_train.json"
        builder.save(str(output_path))
        
        return str(output_path)
    
    def train_new_model(self, data_path: str) -> tuple:
        """Train new model and return results"""
        trainer = DifficultyModelTrainer()
        results = trainer.train(data_path, test_size=0.2)
        
        # Save to temp location first
        temp_model_path = self.models_dir / "difficulty_model_new.pkl"
        trainer.save(str(temp_model_path), results)
        
        return trainer, results, temp_model_path
    
    def get_current_model_accuracy(self) -> Optional[float]:
        """Get accuracy of current deployed model"""
        results_path = self.models_dir / "training_results.json"
        if results_path.exists():
            try:
                with open(results_path) as f:
                    results = json.load(f)
                return results.get("cv_accuracy", results.get("accuracy"))
            except:
                pass
        return None
    
    def deploy_model(self, temp_path: Path):
        """Deploy new model (archive old one first)"""
        current_path = self.models_dir / "difficulty_model.pkl"
        
        # Archive current model if exists
        if current_path.exists():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_path = self.models_dir / "archive" / f"difficulty_model_{timestamp}.pkl"
            shutil.move(str(current_path), str(archive_path))
            print(f"Archived old model to {archive_path}")
        
        # Deploy new model
        shutil.move(str(temp_path), str(current_path))
        print(f"Deployed new model to {current_path}")
        
        # Also move results file
        temp_results = self.models_dir / "training_results.json"
        if (self.models_dir / "training_results.json").exists():
            # Already there from training
            pass
    
    async def run(
        self,
        force: bool = False,
        min_samples: int = 100
    ) -> bool:
        """
        Run the retraining pipeline
        
        Args:
            force: If True, retrain even without improvement
            min_samples: Minimum new samples required
        
        Returns:
            True if new model was deployed
        """
        print("="*60)
        print(f"CLR Router Retraining - {datetime.now().isoformat()}")
        print("="*60)
        
        # Export production samples
        n_samples = await self.export_production_samples(min_samples)
        if n_samples == 0 and not force:
            print("No new samples to train on. Skipping.")
            return False
        
        # Build combined dataset
        print("\nBuilding combined dataset...")
        data_path = self.build_combined_dataset()
        
        # Train new model
        print("\nTraining new model...")
        trainer, results, temp_path = self.train_new_model(data_path)
        
        new_accuracy = results.get("cv_accuracy", results.get("accuracy", 0))
        old_accuracy = self.get_current_model_accuracy()
        
        print(f"\nNew model accuracy: {new_accuracy:.4f}")
        if old_accuracy:
            print(f"Current model accuracy: {old_accuracy:.4f}")
            improvement = new_accuracy - old_accuracy
            print(f"Improvement: {improvement:+.4f}")
        else:
            improvement = float('inf')  # No old model, always deploy
        
        # Decide whether to deploy
        should_deploy = force or improvement >= self.min_improvement or old_accuracy is None
        
        if should_deploy:
            print("\n✅ Deploying new model...")
            self.deploy_model(temp_path)
            return True
        else:
            print(f"\n❌ Not deploying (improvement {improvement:.4f} < threshold {self.min_improvement})")
            # Clean up temp model
            if temp_path.exists():
                temp_path.unlink()
            return False


async def main():
    """CLI for scheduled retraining"""
    parser = argparse.ArgumentParser(description="Retrain CLR difficulty model")
    parser.add_argument("--force", "-f", action="store_true",
                        help="Force retraining even without improvement")
    parser.add_argument("--min-samples", "-n", type=int, default=100,
                        help="Minimum new samples required")
    parser.add_argument("--models-dir", "-m", default="models",
                        help="Models directory")
    parser.add_argument("--training-dir", "-t", default="training/data",
                        help="Training data directory")
    
    args = parser.parse_args()
    
    retrainer = RouterRetrainer(
        models_dir=args.models_dir,
        training_dir=args.training_dir
    )
    
    deployed = await retrainer.run(
        force=args.force,
        min_samples=args.min_samples
    )
    
    exit(0 if deployed else 1)


if __name__ == "__main__":
    asyncio.run(main())
