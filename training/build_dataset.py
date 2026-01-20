"""
Build Dataset for Training
Creates training data from multiple sources for the difficulty classifier
"""

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional
import argparse

import pandas as pd
import numpy as np

# Add parent to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.db.models import TierType
from backend.router.analyzer import QueryAnalyzer


@dataclass
class TrainingSample:
    """A single training sample"""
    query: str
    label: str  # RULE, SMALL, or BIG
    source: str
    features: Optional[Dict[str, Any]] = None


class DatasetBuilder:
    """
    Builds training dataset from multiple sources:
    1. Synthetic examples (rule-based generation)
    2. Public QA datasets
    3. Production data (from database)
    """
    
    # Synthetic templates by tier
    RULE_TEMPLATES = [
        # Greetings
        "Hello", "Hi", "Hey", "Good morning", "Good afternoon", "Good evening",
        "Bye", "Goodbye", "See you", "Thanks", "Thank you",
        
        # Time/Date
        "What time is it?", "What's the time?", "Current time",
        "What's today's date?", "What day is it?",
        
        # Simple math
        "2 + 2", "10 * 5", "100 / 4", "15 - 7",
        "What is 5 + 3?", "Calculate 20 * 3",
        
        # Conversions
        "Convert 10 km to miles", "5 kg to pounds",
        "100 Celsius to Fahrenheit", "32 F to C",
    ]
    
    SMALL_TEMPLATES = [
        # Simple questions
        "What is {topic}?",
        "Explain {topic} briefly",
        "Define {topic}",
        "Who was {person}?",
        "When did {event} happen?",
        "What are the benefits of {topic}?",
        "How do you {action}?",
        "What is the difference between {a} and {b}?",
        
        # Summaries
        "Summarize {topic} in a few sentences",
        "Give me a quick overview of {topic}",
        
        # Lists
        "List 3 {items}",
        "What are 5 examples of {topic}?",
    ]
    
    BIG_TEMPLATES = [
        # Complex reasoning
        "Analyze the implications of {topic} on {field}",
        "Compare and contrast {a}, {b}, and {c} with detailed examples",
        "Write a comprehensive guide to {topic} covering all aspects",
        "Explain the step-by-step process to {complex_task} with code examples",
        "Debug this code and explain the issues: {code}",
        "Design a system architecture for {system}",
        "Prove that {mathematical_statement}",
        "Analyze the following research paper and summarize key findings: {paper}",
        
        # Multi-step
        "First explain {topic1}, then show how it relates to {topic2}, and finally provide examples",
        "I need you to: 1) analyze {problem}, 2) propose solutions, 3) recommend the best approach",
        
        # Creative + Technical
        "Write a Python class that implements {algorithm} and explain the time complexity",
        "Create a detailed business plan for {business_idea}",
    ]
    
    # Fill-in values
    TOPICS = [
        "machine learning", "quantum computing", "blockchain", "neural networks",
        "climate change", "photosynthesis", "democracy", "capitalism",
        "the French Revolution", "World War II", "the Renaissance",
        "Python programming", "JavaScript", "SQL databases",
    ]
    
    PERSONS = [
        "Albert Einstein", "Marie Curie", "Leonardo da Vinci",
        "Shakespeare", "Napoleon", "Gandhi",
    ]
    
    ACTIONS = [
        "make coffee", "learn a new language", "start a business",
        "write a resume", "negotiate a salary", "learn programming",
    ]
    
    def __init__(self):
        self.analyzer = QueryAnalyzer()
        self.samples: List[TrainingSample] = []
    
    def generate_synthetic(self, num_samples_per_tier: int = 100) -> int:
        """Generate synthetic training samples"""
        generated = 0
        
        # RULE tier - direct examples
        for template in self.RULE_TEMPLATES:
            self.samples.append(TrainingSample(
                query=template,
                label=TierType.RULE.value,
                source="synthetic"
            ))
            generated += 1
        
        # Add variations
        for _ in range(num_samples_per_tier - len(self.RULE_TEMPLATES)):
            query = random.choice(self.RULE_TEMPLATES)
            # Add minor variations
            if random.random() > 0.5:
                query = query.lower()
            if random.random() > 0.7:
                query = query + "?"
            self.samples.append(TrainingSample(
                query=query,
                label=TierType.RULE.value,
                source="synthetic"
            ))
            generated += 1
        
        # SMALL tier - templated questions
        for _ in range(num_samples_per_tier):
            template = random.choice(self.SMALL_TEMPLATES)
            query = template.format(
                topic=random.choice(self.TOPICS),
                person=random.choice(self.PERSONS),
                event=random.choice(self.TOPICS),
                action=random.choice(self.ACTIONS),
                a=random.choice(self.TOPICS),
                b=random.choice(self.TOPICS),
                items=random.choice(["programming languages", "countries", "books", "movies"]),
            )
            self.samples.append(TrainingSample(
                query=query,
                label=TierType.SMALL.value,
                source="synthetic"
            ))
            generated += 1
        
        # BIG tier - complex templates
        code_samples = [
            "def foo(): return bar(x) + 1",
            "for i in range(n): if arr[i] > max: max = arr[i]",
            "async def fetch(): await response.json()",
        ]
        
        for _ in range(num_samples_per_tier):
            template = random.choice(self.BIG_TEMPLATES)
            query = template.format(
                topic=random.choice(self.TOPICS),
                topic1=random.choice(self.TOPICS),
                topic2=random.choice(self.TOPICS),
                field=random.choice(["society", "economics", "technology", "healthcare"]),
                a=random.choice(self.TOPICS),
                b=random.choice(self.TOPICS),
                c=random.choice(self.TOPICS),
                complex_task=random.choice(["build a REST API", "deploy to Kubernetes", "set up CI/CD"]),
                code=random.choice(code_samples),
                system=random.choice(["e-commerce platform", "social network", "real-time chat"]),
                mathematical_statement=random.choice(["P = NP", "the sum of angles in a triangle is 180°"]),
                paper="[research paper text]",
                problem=random.choice(self.TOPICS),
                algorithm=random.choice(["binary search", "quicksort", "BFS", "dynamic programming"]),
                business_idea=random.choice(["AI startup", "sustainable fashion", "EdTech platform"]),
            )
            self.samples.append(TrainingSample(
                query=query,
                label=TierType.BIG.value,
                source="synthetic"
            ))
            generated += 1
        
        return generated
    
    def add_public_datasets(self, data_dir: Optional[str] = None) -> int:
        """
        Add samples from public QA datasets
        
        Expects JSON files with format:
        [{"question": "...", "difficulty": "easy|medium|hard"}, ...]
        """
        added = 0
        
        if data_dir is None:
            return added
        
        data_path = Path(data_dir)
        if not data_path.exists():
            print(f"Data directory {data_dir} not found")
            return added
        
        difficulty_map = {
            "easy": TierType.RULE.value,
            "medium": TierType.SMALL.value,
            "hard": TierType.BIG.value
        }
        
        for file in data_path.glob("*.json"):
            try:
                with open(file) as f:
                    data = json.load(f)
                
                for item in data:
                    difficulty = item.get("difficulty", "medium")
                    label = difficulty_map.get(difficulty, TierType.SMALL.value)
                    
                    self.samples.append(TrainingSample(
                        query=item.get("question", ""),
                        label=label,
                        source=f"public:{file.stem}"
                    ))
                    added += 1
                    
            except Exception as e:
                print(f"Error loading {file}: {e}")
        
        return added
    
    def add_production_data(self, db_url: Optional[str] = None) -> int:
        """
        Add samples from production database
        
        Uses queries that were successfully handled and have quality feedback
        """
        # This would connect to the production database
        # For now, return 0 as this is for future use
        return 0
    
    def extract_features(self):
        """Extract features for all samples"""
        print(f"Extracting features for {len(self.samples)} samples...")
        
        for i, sample in enumerate(self.samples):
            if sample.features is None:
                features = self.analyzer.analyze(sample.query, compute_embedding=False)
                sample.features = features.to_dict()
            
            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(self.samples)}")
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert samples to DataFrame"""
        records = []
        for sample in self.samples:
            record = {
                "query": sample.query,
                "label": sample.label,
                "source": sample.source
            }
            if sample.features:
                record.update(sample.features)
            records.append(record)
        
        return pd.DataFrame(records)
    
    def save(self, output_path: str):
        """Save dataset to file"""
        df = self.to_dataframe()
        
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.endswith(".csv"):
            df.to_csv(output_path, index=False)
        elif output_path.endswith(".parquet"):
            df.to_parquet(output_path, index=False)
        else:
            df.to_json(output_path, orient="records", indent=2)
        
        print(f"Saved {len(df)} samples to {output_path}")
        
        # Print distribution
        print("\nLabel distribution:")
        print(df["label"].value_counts())
    
    def build(
        self,
        num_synthetic: int = 100,
        public_data_dir: Optional[str] = None,
        include_production: bool = False
    ) -> pd.DataFrame:
        """Build complete dataset"""
        print("Building training dataset...")
        
        # Generate synthetic data
        n = self.generate_synthetic(num_synthetic)
        print(f"Generated {n} synthetic samples")
        
        # Add public datasets
        if public_data_dir:
            n = self.add_public_datasets(public_data_dir)
            print(f"Added {n} samples from public datasets")
        
        # Add production data
        if include_production:
            n = self.add_production_data()
            print(f"Added {n} samples from production")
        
        # Shuffle
        random.shuffle(self.samples)
        
        # Extract features
        self.extract_features()
        
        return self.to_dataframe()


def main():
    """CLI for dataset building"""
    parser = argparse.ArgumentParser(description="Build training dataset for CLR")
    parser.add_argument("--output", "-o", default="training/data/train.json",
                        help="Output file path")
    parser.add_argument("--num-synthetic", "-n", type=int, default=200,
                        help="Number of synthetic samples per tier")
    parser.add_argument("--public-data", "-p", default=None,
                        help="Path to public dataset directory")
    parser.add_argument("--production", action="store_true",
                        help="Include production data")
    
    args = parser.parse_args()
    
    builder = DatasetBuilder()
    builder.build(
        num_synthetic=args.num_synthetic,
        public_data_dir=args.public_data,
        include_production=args.production
    )
    builder.save(args.output)


if __name__ == "__main__":
    main()
