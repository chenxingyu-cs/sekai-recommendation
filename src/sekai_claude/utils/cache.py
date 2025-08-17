"""
Caching utilities for the Sekai recommendation system.
"""

import pickle
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import diskcache as dc
import hashlib


class CacheManager:
    """Manages various types of caching for the recommendation system."""
    
    def __init__(self, cache_dir: str = "cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Initialize different cache stores
        self.disk_cache = dc.Cache(str(self.cache_dir / "diskcache"))
        
        # Create subdirectories for different cache types
        self.embeddings_dir = self.cache_dir / "embeddings"
        self.prompts_dir = self.cache_dir / "prompts"
        self.evaluations_dir = self.cache_dir / "evaluations"
        self.results_dir = self.cache_dir / "results"
        
        for directory in [self.embeddings_dir, self.prompts_dir, self.evaluations_dir, self.results_dir]:
            directory.mkdir(exist_ok=True)
    
    # Embedding caching
    def cache_embeddings(self, embeddings: Dict[int, Any], cache_type: str = "content") -> None:
        """Cache embeddings to disk."""
        filename = f"{cache_type}_embeddings.pkl"
        filepath = self.embeddings_dir / filename
        
        with open(filepath, 'wb') as f:
            pickle.dump(embeddings, f)
        
        print(f"Cached {len(embeddings)} {cache_type} embeddings to {filepath}")
    
    def load_embeddings(self, cache_type: str = "content") -> Optional[Dict[int, Any]]:
        """Load embeddings from cache."""
        filename = f"{cache_type}_embeddings.pkl"
        filepath = self.embeddings_dir / filename
        
        if not filepath.exists():
            return None
        
        with open(filepath, 'rb') as f:
            embeddings = pickle.load(f)
        
        print(f"Loaded {len(embeddings)} {cache_type} embeddings from cache")
        return embeddings
    
    # Prompt caching
    def cache_successful_prompt(self, prompt: str, score: float, iteration: int, user_id: int) -> None:
        """Cache a successful prompt for future use."""
        if score < 0.8:  # Only cache high-performing prompts
            return
        
        prompt_data = {
            'prompt': prompt,
            'score': score,
            'iteration': iteration,
            'user_id': user_id,
            'timestamp': time.time(),
            'hash': self._hash_prompt(prompt)
        }
        
        filename = f"successful_prompt_{user_id}_{iteration}_{score:.3f}.json"
        filepath = self.prompts_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(prompt_data, f, indent=2)
    
    def get_best_prompts(self, min_score: float = 0.8, limit: int = 10) -> List[Dict[str, Any]]:
        """Get the best performing prompts from cache."""
        prompts = []
        
        for prompt_file in self.prompts_dir.glob("successful_prompt_*.json"):
            try:
                with open(prompt_file, 'r') as f:
                    prompt_data = json.load(f)
                
                if prompt_data['score'] >= min_score:
                    prompts.append(prompt_data)
            except Exception as e:
                print(f"Error reading prompt file {prompt_file}: {e}")
        
        # Sort by score descending
        prompts.sort(key=lambda x: x['score'], reverse=True)
        
        return prompts[:limit]
    
    def cache_prompt_evolution(self, user_id: int, prompt_history: List[Dict[str, Any]]) -> None:
        """Cache the complete prompt evolution for a user."""
        evolution_data = {
            'user_id': user_id,
            'prompt_history': prompt_history,
            'timestamp': time.time(),
            'total_iterations': len(prompt_history)
        }
        
        filename = f"prompt_evolution_{user_id}.json"
        filepath = self.prompts_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(evolution_data, f, indent=2)
    
    # Evaluation caching
    def cache_ground_truth(self, user_id: int, ground_truth: List[int], reasoning: str = "") -> None:
        """Cache ground truth recommendations for a user."""
        gt_data = {
            'user_id': user_id,
            'ground_truth': ground_truth,
            'reasoning': reasoning,
            'timestamp': time.time()
        }
        
        filename = f"ground_truth_{user_id}.json"
        filepath = self.evaluations_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(gt_data, f, indent=2)
    
    def load_ground_truth(self, user_id: int) -> Optional[Dict[str, Any]]:
        """Load cached ground truth for a user."""
        filename = f"ground_truth_{user_id}.json"
        filepath = self.evaluations_dir / filename
        
        if not filepath.exists():
            return None
        
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def cache_evaluation_result(self, user_id: int, iteration: int, eval_data: Dict[str, Any]) -> None:
        """Cache evaluation results."""
        eval_data['timestamp'] = time.time()
        
        filename = f"evaluation_{user_id}_{iteration}.json"
        filepath = self.evaluations_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(eval_data, f, indent=2)
    
    # Results caching
    def cache_optimization_result(self, user_id: int, result: Dict[str, Any]) -> None:
        """Cache the complete optimization result."""
        result['cached_at'] = time.time()
        
        filename = f"optimization_result_{user_id}.json"
        filepath = self.results_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(result, f, indent=2, default=str)
        
        print(f"Cached optimization result for user {user_id}")
    
    def load_optimization_result(self, user_id: int) -> Optional[Dict[str, Any]]:
        """Load cached optimization result."""
        filename = f"optimization_result_{user_id}.json"
        filepath = self.results_dir / filename
        
        if not filepath.exists():
            return None
        
        with open(filepath, 'r') as f:
            return json.load(f)
    
    # Generic disk cache methods using diskcache
    def set(self, key: str, value: Any, expire: Optional[int] = None) -> None:
        """Set a value in the disk cache."""
        self.disk_cache.set(key, value, expire=expire)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from the disk cache."""
        return self.disk_cache.get(key, default)
    
    def delete(self, key: str) -> bool:
        """Delete a key from the disk cache."""
        return self.disk_cache.delete(key)
    
    def clear_cache(self, cache_type: str = "all") -> None:
        """Clear specific cache types or all caches."""
        if cache_type == "all":
            self.disk_cache.clear()
            for directory in [self.embeddings_dir, self.prompts_dir, self.evaluations_dir, self.results_dir]:
                self._clear_directory(directory)
            print("Cleared all caches")
        
        elif cache_type == "embeddings":
            self._clear_directory(self.embeddings_dir)
            print("Cleared embeddings cache")
        
        elif cache_type == "prompts":
            self._clear_directory(self.prompts_dir)
            print("Cleared prompts cache")
        
        elif cache_type == "evaluations":
            self._clear_directory(self.evaluations_dir)
            print("Cleared evaluations cache")
        
        elif cache_type == "results":
            self._clear_directory(self.results_dir)
            print("Cleared results cache")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get statistics about cached data."""
        stats = {
            'disk_cache_size': len(self.disk_cache),
            'embeddings_files': len(list(self.embeddings_dir.glob("*.pkl"))),
            'prompt_files': len(list(self.prompts_dir.glob("*.json"))),
            'evaluation_files': len(list(self.evaluations_dir.glob("*.json"))),
            'result_files': len(list(self.results_dir.glob("*.json"))),
            'total_cache_size_mb': self._get_directory_size_mb(self.cache_dir)
        }
        
        return stats
    
    def _hash_prompt(self, prompt: str) -> str:
        """Generate a hash for a prompt."""
        return hashlib.md5(prompt.encode()).hexdigest()
    
    def _clear_directory(self, directory: Path) -> None:
        """Clear all files in a directory."""
        for file_path in directory.glob("*"):
            if file_path.is_file():
                file_path.unlink()
    
    def _get_directory_size_mb(self, directory: Path) -> float:
        """Get the size of a directory in MB."""
        total_size = 0
        for file_path in directory.rglob("*"):
            if file_path.is_file():
                total_size += file_path.stat().st_size
        
        return total_size / (1024 * 1024)  # Convert to MB


def main():
    """Example usage of the CacheManager."""
    
    cache_manager = CacheManager()
    
    # Test embedding caching
    mock_embeddings = {
        123: [0.1, 0.2, 0.3],
        124: [0.4, 0.5, 0.6]
    }
    
    cache_manager.cache_embeddings(mock_embeddings, "content")
    loaded_embeddings = cache_manager.load_embeddings("content")
    print(f"Loaded embeddings: {loaded_embeddings}")
    
    # Test prompt caching
    mock_prompt = "Select 10 stories for user with interests: {user_tags}"
    cache_manager.cache_successful_prompt(mock_prompt, 0.85, 5, 606827)
    
    best_prompts = cache_manager.get_best_prompts(min_score=0.8)
    print(f"Best prompts: {len(best_prompts)}")
    
    # Test ground truth caching
    cache_manager.cache_ground_truth(606827, [123, 124, 125], "Test ground truth")
    gt = cache_manager.load_ground_truth(606827)
    print(f"Ground truth: {gt}")
    
    # Test disk cache
    cache_manager.set("test_key", {"data": "test_value"}, expire=3600)
    cached_value = cache_manager.get("test_key")
    print(f"Cached value: {cached_value}")
    
    # Get cache stats
    stats = cache_manager.get_cache_stats()
    print(f"Cache stats: {stats}")


if __name__ == "__main__":
    main()