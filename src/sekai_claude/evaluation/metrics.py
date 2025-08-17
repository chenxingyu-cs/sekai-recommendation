"""
Metrics calculation and tracking for the recommendation system.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from sklearn.metrics.pairwise import cosine_similarity
import json
import time
from pathlib import Path


class MetricsCalculator:
    """Calculates various recommendation quality metrics."""
    
    def __init__(self):
        self.metric_weights = {
            'semantic_similarity': 0.4,
            'tag_coverage': 0.3,
            'diversity_score': 0.2,
            'engagement_prediction': 0.1
        }
    
    def calculate_semantic_similarity(self, 
                                    recommended_embeddings: np.ndarray,
                                    ideal_embeddings: np.ndarray) -> float:
        """Calculate semantic similarity between recommended and ideal stories."""
        
        if recommended_embeddings.size == 0 or ideal_embeddings.size == 0:
            return 0.0
        
        # Calculate pairwise cosine similarities
        similarities = cosine_similarity(recommended_embeddings, ideal_embeddings)
        
        # Use maximum similarity for each recommended item with any ideal item
        max_similarities = np.max(similarities, axis=1)
        
        # Return average of maximum similarities
        return np.mean(max_similarities)
    
    def calculate_tag_coverage(self, 
                              user_tags: List[str], 
                              story_tags: List[List[str]]) -> float:
        """Calculate how well recommendations cover user's interest tags."""
        
        if not user_tags:
            return 1.0  # No tags to cover
        
        user_tag_set = set(tag.lower().strip() for tag in user_tags)
        covered_tags = set()
        
        for story_tag_list in story_tags:
            story_tag_set = set(tag.lower().strip() for tag in story_tag_list)
            covered_tags.update(story_tag_set.intersection(user_tag_set))
        
        return len(covered_tags) / len(user_tag_set)
    
    def calculate_diversity_score(self, story_features: List[Dict[str, Any]]) -> float:
        """Calculate diversity score based on story features."""
        
        if len(story_features) < 2:
            return 1.0
        
        # Extract tags from each story
        story_tag_sets = []
        for story in story_features:
            tags = set()
            
            # Add character tags
            if 'character_tags' in story:
                char_tags = story['character_tags']
                if isinstance(char_tags, str):
                    tags.update(char_tags.split(','))
                elif isinstance(char_tags, list):
                    tags.update(char_tags)
            
            # Add narrative tags
            if 'narrative_tags' in story:
                narr_tags = story['narrative_tags']
                if isinstance(narr_tags, str):
                    tags.update(narr_tags.split(','))
                elif isinstance(narr_tags, list):
                    tags.update(narr_tags)
            
            # Clean tags
            tags = {tag.lower().strip() for tag in tags if tag.strip()}
            story_tag_sets.append(tags)
        
        # Calculate pairwise diversity (1 - similarity)
        total_diversity = 0
        pair_count = 0
        
        for i in range(len(story_tag_sets)):
            for j in range(i + 1, len(story_tag_sets)):
                tags1, tags2 = story_tag_sets[i], story_tag_sets[j]
                
                if not tags1 and not tags2:
                    similarity = 1.0
                elif not tags1 or not tags2:
                    similarity = 0.0
                else:
                    intersection = len(tags1.intersection(tags2))
                    union = len(tags1.union(tags2))
                    similarity = intersection / union if union > 0 else 0.0
                
                diversity = 1 - similarity
                total_diversity += diversity
                pair_count += 1
        
        return total_diversity / pair_count if pair_count > 0 else 0.0
    
    def calculate_engagement_prediction(self, engagement_scores: List[float]) -> float:
        """Calculate predicted engagement based on historical engagement scores."""
        
        if not engagement_scores:
            return 0.0
        
        # Return average engagement score
        return np.mean(engagement_scores)
    
    def calculate_composite_score(self, metrics: Dict[str, float]) -> float:
        """Calculate weighted composite score from individual metrics."""
        
        composite = 0.0
        total_weight = 0.0
        
        for metric_name, weight in self.metric_weights.items():
            if metric_name in metrics:
                composite += weight * metrics[metric_name]
                total_weight += weight
        
        return composite / total_weight if total_weight > 0 else 0.0
    
    def calculate_all_metrics(self,
                             user_profile: Dict[str, Any],
                             recommended_stories: List[Dict[str, Any]],
                             ideal_stories: Optional[List[Dict[str, Any]]] = None,
                             recommended_embeddings: Optional[np.ndarray] = None,
                             ideal_embeddings: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Calculate all metrics for a set of recommendations."""
        
        metrics = {}
        
        # Semantic similarity (if embeddings provided)
        if recommended_embeddings is not None and ideal_embeddings is not None:
            metrics['semantic_similarity'] = self.calculate_semantic_similarity(
                recommended_embeddings, ideal_embeddings
            )
        else:
            # Fallback: calculate based on tag overlap with ideal stories
            if ideal_stories:
                metrics['semantic_similarity'] = self._calculate_tag_based_similarity(
                    recommended_stories, ideal_stories
                )
            else:
                metrics['semantic_similarity'] = 0.5  # Neutral score
        
        # Tag coverage
        user_tags = user_profile.get('interest_tags', [])
        story_tags = [self._extract_all_tags(story) for story in recommended_stories]
        metrics['tag_coverage'] = self.calculate_tag_coverage(user_tags, story_tags)
        
        # Diversity
        metrics['diversity_score'] = self.calculate_diversity_score(recommended_stories)
        
        # Engagement prediction
        engagement_scores = [
            story.get('engagement_score', story.get('metadata', {}).get('engagement_score', 0))
            for story in recommended_stories
        ]
        metrics['engagement_prediction'] = self.calculate_engagement_prediction(engagement_scores)
        
        # Composite score
        metrics['composite_score'] = self.calculate_composite_score(metrics)
        
        return metrics
    
    def _calculate_tag_based_similarity(self,
                                      recommended_stories: List[Dict[str, Any]],
                                      ideal_stories: List[Dict[str, Any]]) -> float:
        """Calculate similarity based on tag overlap (fallback for embeddings)."""
        
        # Extract tags from recommended stories
        rec_tags = set()
        for story in recommended_stories:
            rec_tags.update(self._extract_all_tags(story))
        
        # Extract tags from ideal stories
        ideal_tags = set()
        for story in ideal_stories:
            ideal_tags.update(self._extract_all_tags(story))
        
        if not rec_tags or not ideal_tags:
            return 0.0
        
        # Calculate Jaccard similarity
        intersection = len(rec_tags.intersection(ideal_tags))
        union = len(rec_tags.union(ideal_tags))
        
        return intersection / union if union > 0 else 0.0
    
    def _extract_all_tags(self, story: Dict[str, Any]) -> List[str]:
        """Extract all tags from a story."""
        
        tags = []
        
        # Get metadata if it exists
        metadata = story.get('metadata', story)
        
        # Extract character tags
        char_tags = metadata.get('character_tags', '')
        if isinstance(char_tags, str) and char_tags:
            tags.extend(char_tags.split(','))
        elif isinstance(char_tags, list):
            tags.extend(char_tags)
        
        # Extract narrative tags
        narr_tags = metadata.get('narrative_tags', '')
        if isinstance(narr_tags, str) and narr_tags:
            tags.extend(narr_tags.split(','))
        elif isinstance(narr_tags, list):
            tags.extend(narr_tags)
        
        # Clean and return tags
        return [tag.lower().strip() for tag in tags if tag.strip()]


class MetricsTracker:
    """Tracks metrics over time and provides analytics."""
    
    def __init__(self, logs_dir: str = "logs"):
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(exist_ok=True)
        
        self.metrics_history = []
        self.user_metrics = {}
    
    def log_metrics(self, user_id: int, iteration: int, metrics: Dict[str, float], 
                   additional_info: Optional[Dict[str, Any]] = None) -> None:
        """Log metrics for a specific user and iteration."""
        
        log_entry = {
            'timestamp': time.time(),
            'user_id': user_id,
            'iteration': iteration,
            'metrics': metrics,
            'additional_info': additional_info or {}
        }
        
        self.metrics_history.append(log_entry)
        
        # Update user-specific metrics
        if user_id not in self.user_metrics:
            self.user_metrics[user_id] = []
        
        self.user_metrics[user_id].append(log_entry)
    
    def get_user_metrics_history(self, user_id: int) -> List[Dict[str, Any]]:
        """Get metrics history for a specific user."""
        return self.user_metrics.get(user_id, [])
    
    def get_metric_trend(self, user_id: int, metric_name: str) -> List[float]:
        """Get trend for a specific metric for a user."""
        
        user_history = self.get_user_metrics_history(user_id)
        return [entry['metrics'].get(metric_name, 0) for entry in user_history]
    
    def calculate_improvement_rate(self, user_id: int, metric_name: str) -> float:
        """Calculate improvement rate for a metric."""
        
        trend = self.get_metric_trend(user_id, metric_name)
        
        if len(trend) < 2:
            return 0.0
        
        # Calculate average improvement per iteration
        improvements = [trend[i] - trend[i-1] for i in range(1, len(trend))]
        return np.mean(improvements)
    
    def get_best_metrics(self, user_id: Optional[int] = None) -> Dict[str, float]:
        """Get best achieved metrics (across all users or for specific user)."""
        
        if user_id:
            history = self.get_user_metrics_history(user_id)
        else:
            history = self.metrics_history
        
        if not history:
            return {}
        
        # Find best values for each metric
        best_metrics = {}
        metric_names = ['semantic_similarity', 'tag_coverage', 'diversity_score', 
                       'engagement_prediction', 'composite_score']
        
        for metric_name in metric_names:
            values = [entry['metrics'].get(metric_name, 0) for entry in history]
            if values:
                best_metrics[metric_name] = max(values)
        
        return best_metrics
    
    def generate_metrics_report(self, user_id: Optional[int] = None) -> Dict[str, Any]:
        """Generate a comprehensive metrics report."""
        
        if user_id:
            history = self.get_user_metrics_history(user_id)
            title = f"Metrics Report for User {user_id}"
        else:
            history = self.metrics_history
            title = "Overall Metrics Report"
        
        if not history:
            return {'title': title, 'message': 'No metrics data available'}
        
        # Calculate statistics
        best_metrics = self.get_best_metrics(user_id)
        
        # Calculate average metrics
        avg_metrics = {}
        metric_names = ['semantic_similarity', 'tag_coverage', 'diversity_score', 
                       'engagement_prediction', 'composite_score']
        
        for metric_name in metric_names:
            values = [entry['metrics'].get(metric_name, 0) for entry in history]
            if values:
                avg_metrics[metric_name] = np.mean(values)
        
        # Calculate improvement trends
        improvement_rates = {}
        if user_id:
            for metric_name in metric_names:
                improvement_rates[metric_name] = self.calculate_improvement_rate(user_id, metric_name)
        
        # Generate report
        report = {
            'title': title,
            'total_iterations': len(history),
            'best_metrics': best_metrics,
            'average_metrics': avg_metrics,
            'improvement_rates': improvement_rates,
            'generated_at': time.time()
        }
        
        if not user_id:
            # Add multi-user statistics
            unique_users = len(set(entry['user_id'] for entry in history))
            report['unique_users'] = unique_users
            
            # Success rate (users achieving target score)
            target_score = 0.75
            successful_users = set()
            for entry in history:
                if entry['metrics'].get('composite_score', 0) >= target_score:
                    successful_users.add(entry['user_id'])
            
            report['success_rate'] = len(successful_users) / unique_users if unique_users > 0 else 0
        
        return report
    
    def save_metrics_history(self, filename: Optional[str] = None) -> str:
        """Save metrics history to a JSON file."""
        
        if not filename:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"metrics_history_{timestamp}.json"
        
        filepath = self.logs_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(self.metrics_history, f, indent=2, default=str)
        
        return str(filepath)
    
    def load_metrics_history(self, filepath: str) -> None:
        """Load metrics history from a JSON file."""
        
        with open(filepath, 'r') as f:
            self.metrics_history = json.load(f)
        
        # Rebuild user metrics index
        self.user_metrics = {}
        for entry in self.metrics_history:
            user_id = entry['user_id']
            if user_id not in self.user_metrics:
                self.user_metrics[user_id] = []
            self.user_metrics[user_id].append(entry)


def main():
    """Example usage of metrics calculation and tracking."""
    
    # Initialize metrics calculator
    calculator = MetricsCalculator()
    
    # Example data
    user_profile = {
        'interest_tags': ['naruto', 'romance', 'action', 'anime']
    }
    
    recommended_stories = [
        {
            'metadata': {
                'character_tags': 'naruto,sasuke',
                'narrative_tags': 'romance,action',
                'engagement_score': 0.7
            }
        },
        {
            'metadata': {
                'character_tags': 'anime_characters',
                'narrative_tags': 'slice_of_life',
                'engagement_score': 0.5
            }
        }
    ]
    
    # Calculate metrics
    metrics = calculator.calculate_all_metrics(user_profile, recommended_stories)
    
    print("Calculated Metrics:")
    for metric_name, value in metrics.items():
        print(f"  {metric_name}: {value:.3f}")
    
    # Test metrics tracking
    tracker = MetricsTracker()
    
    # Log some example metrics
    for iteration in range(3):
        test_metrics = {
            'semantic_similarity': 0.4 + iteration * 0.1,
            'tag_coverage': 0.5 + iteration * 0.1,
            'diversity_score': 0.6,
            'engagement_prediction': 0.5 + iteration * 0.05,
            'composite_score': 0.5 + iteration * 0.08
        }
        
        tracker.log_metrics(606827, iteration, test_metrics)
    
    # Generate report
    report = tracker.generate_metrics_report(606827)
    print(f"\nMetrics Report:")
    print(f"Total iterations: {report['total_iterations']}")
    print(f"Best composite score: {report['best_metrics'].get('composite_score', 0):.3f}")
    print(f"Average composite score: {report['average_metrics'].get('composite_score', 0):.3f}")


if __name__ == "__main__":
    main()