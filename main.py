"""
Main execution script for the Sekai recommendation optimization system.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from sekai_claude.utils.data_loader import DataLoader
from sekai_claude.indexing.embeddings import EmbeddingGenerator
from sekai_claude.indexing.chromadb_manager import ChromaDBManager
from sekai_claude.workflow.graph import RecommendationOptimizationWorkflow
from sekai_claude.utils.cache import CacheManager
from sekai_claude.workflow.state import get_optimization_summary


class SekaiRecommendationSystem:
    """Main class for the Sekai recommendation optimization system."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the recommendation system."""

        # Load environment variables
        load_dotenv()

        # Set default configuration
        self.config = self._get_default_config()
        if config:
            self.config.update(config)

        # Initialize components
        self.data_loader = None
        self.embedder = None
        self.chroma_manager = None
        self.cache_manager = None
        self.workflow = None

        # Data storage
        self.users_df = None
        self.contents_df = None
        self.interactions_df = None
        self.content_embeddings = None
        self.user_embeddings = None

        print("[SYSTEM] Sekai Recommendation System initialized")

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            "data_dir": "data",
            "cache_dir": "cache",
            "logs_dir": "logs",
            "target_score": 0.75,
            "max_iterations": 10,
            "plateau_threshold": 3,
            "improvement_threshold": 0.01,
            "embedding_model": "all-MiniLM-L6-v2",
            "max_candidates": 100,
            "force_rebuild_embeddings": False,
            "force_rebuild_chromadb": False,
        }

    def setup(self) -> None:
        """Set up all system components."""

        print("[SETUP] Setting up system components...")

        # Create directories
        Path(self.config["logs_dir"]).mkdir(exist_ok=True)

        # Initialize components
        self.data_loader = DataLoader(self.config["data_dir"])
        self.embedder = EmbeddingGenerator(
            self.config["embedding_model"], self.config["cache_dir"]
        )
        self.chroma_manager = ChromaDBManager(self.config["cache_dir"] + "/chromadb")
        self.cache_manager = CacheManager(self.config["cache_dir"])

        print("[SETUP] Components initialized successfully")

    def load_and_process_data(self) -> None:
        """Load and process all data."""

        print("[DATA] Loading and processing data...")

        # Load raw data
        self.users_df, self.contents_df, self.interactions_df = (
            self.data_loader.load_data()
        )

        # Preprocess data
        self.users_df = self.data_loader.preprocess_users()
        self.contents_df = self.data_loader.preprocess_contents()
        self.interactions_df = self.data_loader.preprocess_interactions()

        # Print dataset summary
        summary = self.data_loader.get_dataset_summary()
        print("[DATA] Dataset Summary:")
        for key, value in summary.items():
            print(f"   {key}: {value}")

        print("[DATA] Data loaded and processed successfully")

    def build_embeddings(self) -> None:
        """Build or load embeddings for content and users."""

        print("[EMBEDDINGS] Building embeddings...")

        # Generate content embeddings
        self.content_embeddings = self.embedder.generate_content_embeddings(
            self.contents_df, force_regenerate=self.config["force_rebuild_embeddings"]
        )

        # Generate user embeddings
        self.user_embeddings = self.embedder.generate_user_embeddings(
            self.users_df, force_regenerate=self.config["force_rebuild_embeddings"]
        )

        print(
            f"[EMBEDDINGS] Generated embeddings successfully: {len(self.content_embeddings)} content, {len(self.user_embeddings)} users"
        )

    def setup_chromadb(self) -> None:
        """Set up ChromaDB with content embeddings."""

        print("[CHROMADB] Setting up ChromaDB...")

        # Create collection
        collection = self.chroma_manager.create_collection(
            reset=self.config["force_rebuild_chromadb"]
        )

        # Check if collection is empty or rebuild requested
        stats = self.chroma_manager.get_collection_stats()

        if stats["total_content"] == 0 or self.config["force_rebuild_chromadb"]:
            # Compute metadata and add to ChromaDB
            metadata_df = self.embedder.compute_content_metadata(
                self.contents_df, self.interactions_df
            )
            self.chroma_manager.add_content_to_collection(
                self.content_embeddings, metadata_df
            )

            # Update stats
            stats = self.chroma_manager.get_collection_stats()

        print(f"[CHROMADB] ChromaDB ready with {stats['total_content']} stories")

    def get_test_users(self, num_users: int = 3) -> List[Dict[str, Any]]:
        """Get test users for optimization."""

        print(f"[USERS] Selecting {num_users} test users...")

        # Sort users by number of interests (more interesting users first)
        sorted_users = self.users_df.sort_values("num_interests", ascending=False)

        test_users = []
        for _, user_row in sorted_users.head(num_users).iterrows():
            user_profile = {
                "user_id": int(user_row["user_id"]),
                "interest_tags": user_row["interest_tags_list"],
                "interaction_history": self.data_loader.get_user_interaction_history(
                    user_row["user_id"]
                ),
                "num_interests": int(user_row["num_interests"]),
            }
            test_users.append(user_profile)

        print("Selected test users:")
        for user in test_users:
            print(
                f"   User {user['user_id']}: {user['num_interests']} interests, {len(user['interaction_history'])} interactions"
            )

        return test_users

    def get_candidates_for_user(
        self, user_profile: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Get candidate recommendations for a user."""

        user_id = user_profile["user_id"]
        user_embedding = self.user_embeddings[user_id]
        user_tags = user_profile["interest_tags"]
        exclude_history = user_profile["interaction_history"]

        # Get candidates from ChromaDB
        candidates = self.chroma_manager.get_candidate_content(
            user_embedding=user_embedding,
            user_tags=user_tags,
            n_candidates=self.config["max_candidates"],
            exclude_content_ids=exclude_history,
        )

        return candidates

    async def run_optimization_for_user(
        self, user_profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run optimization for a single user."""

        user_id = user_profile["user_id"]
        print(f"\n[OPTIMIZATION] Starting optimization for user {user_id}")

        # Check if we have cached results
        cached_result = self.cache_manager.load_optimization_result(user_id)
        if cached_result and not self.config.get("force_rerun", False):
            print(f"[CACHE] Using cached result for user {user_id}")
            return cached_result

        # Get candidates
        candidates = self.get_candidates_for_user(user_profile)

        if not candidates:
            print(f"[ERROR] No candidates found for user {user_id}")
            return {"success": False, "error": "No candidates found"}

        print(f"[CANDIDATES] Found {len(candidates)} candidates")

        # Initialize workflow if not done
        if not self.workflow:
            self.workflow = RecommendationOptimizationWorkflow(
                chroma_manager=self.chroma_manager, data_loader=self.data_loader
            )

        # Run optimization
        result = await self.workflow.run_optimization(
            user_id=user_id,
            user_profile=user_profile,
            candidates=candidates,
            config={
                "target_score": self.config["target_score"],
                "max_iterations": self.config["max_iterations"],
            },
        )

        # Cache the result
        if result["success"]:
            self.cache_manager.cache_optimization_result(user_id, result)

            # Cache successful prompts
            final_state = result["final_state"]
            if final_state["last_eval_score"] >= 0.8:
                self.cache_manager.cache_successful_prompt(
                    final_state["current_prompt"],
                    final_state["last_eval_score"],
                    final_state["iteration"],
                    user_id,
                )

            # Cache prompt evolution
            self.cache_manager.cache_prompt_evolution(
                user_id, final_state["prompt_history"]
            )

        return result

    async def run_full_optimization(self, num_test_users: int = 3) -> Dict[str, Any]:
        """Run optimization for multiple test users."""

        print(
            f"\n[OPTIMIZATION] Starting full optimization with {num_test_users} test users"
        )
        start_time = time.time()

        # Get test users
        test_users = self.get_test_users(num_test_users)

        # Run optimization for each user
        results = {}
        successful_optimizations = 0

        for i, user_profile in enumerate(test_users, 1):
            user_id = user_profile["user_id"]
            print(f"\n{'='*60}")
            print(f"OPTIMIZATION {i}/{len(test_users)} - USER {user_id}")
            print(f"{'='*60}")

            try:
                result = await self.run_optimization_for_user(user_profile)
                results[user_id] = result

                if result["success"]:
                    successful_optimizations += 1
                    summary = result["summary"]
                    print(
                        f"[SUCCESS] Score {summary.final_score:.3f} in {summary.total_iterations} iterations"
                    )
                else:
                    print(f"[FAILED] {result.get('error', 'Unknown error')}")

            except Exception as e:
                print(f"[ERROR] {str(e)}")
                results[user_id] = {"success": False, "error": str(e)}

        total_time = time.time() - start_time

        # Generate overall summary
        overall_summary = {
            "total_users": len(test_users),
            "successful_optimizations": successful_optimizations,
            "success_rate": successful_optimizations / len(test_users),
            "total_time": total_time,
            "average_time_per_user": total_time / len(test_users),
            "results": results,
        }

        # Save summary to logs
        self._save_optimization_summary(overall_summary)

        print(f"\n{'='*60}")
        print(f"OPTIMIZATION COMPLETE")
        print(f"{'='*60}")
        print(
            f"Success Rate: {overall_summary['success_rate']:.1%} ({successful_optimizations}/{len(test_users)})"
        )
        print(f"Total Time: {total_time:.1f}s")
        print(f"Average Time per User: {overall_summary['average_time_per_user']:.1f}s")

        return overall_summary

    def _save_optimization_summary(self, summary: Dict[str, Any]) -> None:
        """Save optimization summary to logs."""

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"optimization_summary_{timestamp}.json"
        filepath = Path(self.config["logs_dir"]) / filename

        with open(filepath, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"[LOG] Summary saved to {filepath}")

    def get_recommendations(
        self, user_id: int, num_recommendations: int = 10
    ) -> List[Dict[str, Any]]:
        """Get final recommendations for a user (after optimization)."""

        # Try to load from cache first
        cached_result = self.cache_manager.load_optimization_result(user_id)

        if cached_result and cached_result["success"]:
            recommendation_ids = cached_result["recommendations"]

            # Get full story details
            story_details = self.chroma_manager.get_content_by_ids(recommendation_ids)

            recommendations = []
            for i, story_id in enumerate(recommendation_ids):
                if i < len(story_details["metadatas"]):
                    metadata = story_details["metadatas"][i]
                    document = (
                        story_details["documents"][i]
                        if i < len(story_details["documents"])
                        else ""
                    )

                    recommendations.append(
                        {
                            "rank": i + 1,
                            "content_id": story_id,
                            "title": metadata.get("title", "Unknown"),
                            "character_tags": metadata.get("character_tags", ""),
                            "narrative_tags": metadata.get("narrative_tags", ""),
                            "engagement_score": metadata.get("engagement_score", 0),
                            "document": document,
                        }
                    )

            return recommendations

        else:
            print(f"No optimized recommendations found for user {user_id}")
            return []


async def main():
    """Main entry point."""

    parser = argparse.ArgumentParser(
        description="Sekai Recommendation Optimization System"
    )
    parser.add_argument("--num-users", type=int, default=3, help="Number of test users")
    parser.add_argument(
        "--target-score", type=float, default=0.75, help="Target optimization score"
    )
    parser.add_argument(
        "--max-iterations", type=int, default=10, help="Maximum optimization iterations"
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuild of embeddings and ChromaDB",
    )
    parser.add_argument(
        "--user-id", type=int, help="Run optimization for specific user ID only"
    )

    args = parser.parse_args()

    # Check for API key
    if not os.getenv("GOOGLE_API_KEY"):
        print("[ERROR] GOOGLE_API_KEY environment variable not set")
        print("Please create a .env file with your Google API key:")
        print("GOOGLE_API_KEY=your_api_key_here")
        sys.exit(1)

    # Create system configuration
    config = {
        "target_score": args.target_score,
        "max_iterations": args.max_iterations,
        "force_rebuild_embeddings": args.force_rebuild,
        "force_rebuild_chromadb": args.force_rebuild,
    }

    try:
        # Initialize system
        system = SekaiRecommendationSystem(config)

        # Setup components
        system.setup()

        # Load and process data
        system.load_and_process_data()

        # Build embeddings
        system.build_embeddings()

        # Setup ChromaDB
        system.setup_chromadb()

        # Run optimization
        if args.user_id:
            # Run for specific user
            user_row = system.users_df[system.users_df["user_id"] == args.user_id]
            if user_row.empty:
                print(f"[ERROR] User {args.user_id} not found")
                sys.exit(1)

            user_profile = {
                "user_id": int(args.user_id),
                "interest_tags": user_row.iloc[0]["interest_tags_list"],
                "interaction_history": system.data_loader.get_user_interaction_history(
                    args.user_id
                ),
                "num_interests": int(user_row.iloc[0]["num_interests"]),
            }

            result = await system.run_optimization_for_user(user_profile)

            if result["success"]:
                print(f"\n[SUCCESS] Optimization successful!")
                recommendations = system.get_recommendations(args.user_id)

                print(
                    f"\n[RECOMMENDATIONS] Final Recommendations for User {args.user_id}:"
                )
                for rec in recommendations:
                    print(
                        f"   {rec['rank']}. {rec['title']} (Score: {rec['engagement_score']:.3f})"
                    )
            else:
                print(
                    f"[ERROR] Optimization failed: {result.get('error', 'Unknown error')}"
                )

        else:
            # Run full optimization
            summary = await system.run_full_optimization(args.num_users)

            # Show best performing prompts
            best_prompts = system.cache_manager.get_best_prompts(min_score=0.8, limit=3)
            if best_prompts:
                print(f"\n[RESULTS] Best Performing Prompts:")
                for i, prompt_data in enumerate(best_prompts, 1):
                    print(
                        f"   {i}. Score: {prompt_data['score']:.3f} (User {prompt_data['user_id']}, Iteration {prompt_data['iteration']})"
                    )

    except KeyboardInterrupt:
        print("\n[INFO] Optimization interrupted by user")
        sys.exit(0)

    except Exception as e:
        print(f"[FATAL] Fatal error: {str(e)}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
