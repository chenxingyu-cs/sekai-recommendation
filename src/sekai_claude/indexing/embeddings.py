"""
Embedding generation utilities for the Sekai recommendation system.
"""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional
import pickle
import os
from pathlib import Path
from tqdm import tqdm


class EmbeddingGenerator:
    """Handles embedding generation for content and users."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_dir: str = "cache"):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

        # Initialize sentence transformer
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

    def generate_content_embeddings(
        self, contents_df: pd.DataFrame, force_regenerate: bool = False
    ) -> Dict[int, np.ndarray]:
        """Generate embeddings for all content."""
        cache_file = self.cache_dir / "content_embeddings.pkl"

        # Try to load from cache
        if cache_file.exists() and not force_regenerate:
            print(f"Loading content embeddings from cache: {cache_file}")
            with open(cache_file, "rb") as f:
                return pickle.load(f)

        print(f"Generating content embeddings for {len(contents_df)} stories...")
        embeddings = {}

        for idx, row in tqdm(
            contents_df.iterrows(), total=len(contents_df), desc="Embedding content"
        ):
            content_id = row["content_id"]

            # Combine title and intro for richer embeddings
            text = f"Title: {row['title']}\nIntro: {row['intro']}"

            # Add character information if available
            if "character_list_parsed" in row and row["character_list_parsed"]:
                characters = ", ".join(row["character_list_parsed"])
                text += f"\nCharacters: {characters}"

            # Generate embedding
            embedding = self.model.encode(text, convert_to_numpy=True)
            embeddings[content_id] = embedding

        # Cache embeddings
        with open(cache_file, "wb") as f:
            pickle.dump(embeddings, f)

        print(f"Content embeddings cached to: {cache_file}")
        return embeddings

    def generate_user_embeddings(
        self, users_df: pd.DataFrame, force_regenerate: bool = False
    ) -> Dict[int, np.ndarray]:
        """Generate embeddings for user interest profiles."""
        cache_file = self.cache_dir / "user_embeddings.pkl"

        # Try to load from cache
        if cache_file.exists() and not force_regenerate:
            print(f"Loading user embeddings from cache: {cache_file}")
            with open(cache_file, "rb") as f:
                return pickle.load(f)

        print(f"Generating user embeddings for {len(users_df)} users...")
        embeddings = {}

        for idx, row in tqdm(
            users_df.iterrows(), total=len(users_df), desc="Embedding users"
        ):
            user_id = row["user_id"]

            # Create text representation of user interests
            if "interest_tags_list" in row and row["interest_tags_list"]:
                interests_text = "User interests: " + ", ".join(
                    row["interest_tags_list"]
                )
            else:
                # Fallback to raw tags
                interests_text = "User interests: " + row["user_interest_tags"]

            # Generate embedding
            embedding = self.model.encode(interests_text, convert_to_numpy=True)
            embeddings[user_id] = embedding

        # Cache embeddings
        with open(cache_file, "wb") as f:
            pickle.dump(embeddings, f)

        print(f"User embeddings cached to: {cache_file}")
        return embeddings

    def extract_character_tags(self, character_list: List[str]) -> List[str]:
        """Extract character-based tags from character names."""
        character_tags = []

        # Common anime/franchise keywords to extract
        franchise_keywords = [
            "naruto",
            "genshin",
            "demon slayer",
            "my hero academia",
            "jujutsu kaisen",
            "one piece",
            "dragon ball",
            "chainsaw man",
            "bleach",
            "attack on titan",
            "death note",
            "fullmetal alchemist",
            "sailor moon",
            "pokemon",
            "digimon",
        ]

        for char in character_list:
            char_lower = char.lower()

            # Extract franchise tags
            for franchise in franchise_keywords:
                if franchise in char_lower:
                    character_tags.append(franchise.replace(" ", "_"))

            # Extract character type tags (simplified)
            if any(word in char_lower for word in ["student", "teacher", "sensei"]):
                character_tags.append("school_setting")
            if any(word in char_lower for word in ["ninja", "shinobi"]):
                character_tags.append("ninja_theme")
            if any(word in char_lower for word in ["demon", "devil", "evil"]):
                character_tags.append("supernatural")

        return list(set(character_tags))  # Remove duplicates

    def extract_narrative_tags(self, intro: str, title: str) -> List[str]:
        """Extract narrative/theme tags from story content."""
        text = f"{title} {intro}".lower()
        narrative_tags = []

        # Theme detection keywords
        themes = {
            "romance": [
                "love",
                "romance",
                "romantic",
                "dating",
                "relationship",
                "crush",
                "kiss",
                "heart",
            ],
            "action": [
                "fight",
                "battle",
                "combat",
                "attack",
                "power",
                "strength",
                "defeat",
                "warrior",
            ],
            "comedy": [
                "funny",
                "laugh",
                "joke",
                "humor",
                "comedy",
                "hilarious",
                "amusing",
            ],
            "drama": [
                "dramatic",
                "tension",
                "conflict",
                "emotional",
                "intense",
                "serious",
            ],
            "school": [
                "school",
                "classroom",
                "student",
                "teacher",
                "class",
                "academy",
                "university",
            ],
            "supernatural": [
                "supernatural",
                "magic",
                "magical",
                "power",
                "ability",
                "demon",
                "spirit",
            ],
            "slice_of_life": [
                "daily",
                "everyday",
                "normal",
                "casual",
                "peaceful",
                "ordinary",
            ],
            "harem": ["harem", "multiple girls", "several women", "many admirers"],
            "isekai": [
                "isekai",
                "another world",
                "different world",
                "transported",
                "reincarnated",
            ],
            "yandere": ["yandere", "obsessive", "possessive", "crazy love", "stalker"],
            "tsundere": ["tsundere", "cold but caring", "harsh exterior"],
            "fantasy": [
                "fantasy",
                "magical",
                "dragon",
                "knight",
                "kingdom",
                "princess",
                "prince",
            ],
            "adventure": [
                "adventure",
                "journey",
                "quest",
                "explore",
                "travel",
                "discover",
            ],
        }

        # Extract matching themes
        for theme, keywords in themes.items():
            if any(keyword in text for keyword in keywords):
                narrative_tags.append(theme)

        return narrative_tags

    def compute_content_metadata(
        self, contents_df: pd.DataFrame, interactions_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Compute rich metadata for content including engagement scores."""
        metadata_df = contents_df.copy()

        # Extract character tags
        metadata_df["character_tags"] = metadata_df["character_list_parsed"].apply(
            lambda x: self.extract_character_tags(x) if x else []
        )

        # Extract narrative tags
        metadata_df["narrative_tags"] = metadata_df.apply(
            lambda row: self.extract_narrative_tags(row["intro"], row["title"]), axis=1
        )

        # Compute engagement scores
        engagement_stats = (
            interactions_df.groupby("content_id")
            .agg({"interaction_count": ["sum", "mean", "count"], "user_id": "nunique"})
            .round(2)
        )

        engagement_stats.columns = [
            "total_interactions",
            "avg_interactions",
            "num_interactions",
            "unique_users",
        ]
        engagement_stats = engagement_stats.reset_index()

        # Merge engagement data
        metadata_df = metadata_df.merge(engagement_stats, on="content_id", how="left")
        metadata_df = metadata_df.fillna(0)  # Fill NaN for content with no interactions

        # Normalize engagement score (0-1 scale)
        if metadata_df["total_interactions"].max() > 0:
            metadata_df["engagement_score"] = (
                metadata_df["total_interactions"]
                / metadata_df["total_interactions"].max()
            )
        else:
            metadata_df["engagement_score"] = 0.0

        # Find popular user tags for each content
        popular_tags = self._compute_popular_user_tags(metadata_df, interactions_df)
        metadata_df["popular_with_users"] = metadata_df["content_id"].map(popular_tags)

        return metadata_df

    def _compute_popular_user_tags(
        self, contents_df: pd.DataFrame, interactions_df: pd.DataFrame
    ) -> Dict[int, List[str]]:
        """Compute which user interest tags are popular for each content."""
        # This would require user data - simplified implementation
        popular_tags = {}

        for content_id in contents_df["content_id"]:
            # Get users who interacted with this content
            content_users = interactions_df[
                interactions_df["content_id"] == content_id
            ]["user_id"].tolist()

            # For now, return empty list - would need user interest data
            popular_tags[content_id] = []

        return popular_tags

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        content_embeddings: Dict[int, np.ndarray],
        k: int = 100,
    ) -> List[tuple]:
        """Perform similarity search using cosine similarity."""
        similarities = []

        for content_id, embedding in content_embeddings.items():
            # Compute cosine similarity
            similarity = np.dot(query_embedding, embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
            )
            similarities.append((content_id, similarity))

        # Sort by similarity and return top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:k]


def main():
    """Example usage of the EmbeddingGenerator."""
    from sekai_claude.utils.data_loader import DataLoader

    # Load data
    loader = DataLoader()
    users_df, contents_df, interactions_df = loader.load_data()
    users_df = loader.preprocess_users()
    contents_df = loader.preprocess_contents()

    # Generate embeddings
    embedder = EmbeddingGenerator()

    # Generate content embeddings
    content_embeddings = embedder.generate_content_embeddings(contents_df)
    print(f"Generated {len(content_embeddings)} content embeddings")

    # Generate user embeddings
    user_embeddings = embedder.generate_user_embeddings(users_df)
    print(f"Generated {len(user_embeddings)} user embeddings")

    # Compute metadata
    metadata_df = embedder.compute_content_metadata(contents_df, interactions_df)
    print(f"Computed metadata for {len(metadata_df)} stories")

    # Example similarity search
    if len(user_embeddings) > 0:
        first_user_id = list(user_embeddings.keys())[0]
        user_embedding = user_embeddings[first_user_id]

        similar_content = embedder.similarity_search(
            user_embedding, content_embeddings, k=5
        )
        print(f"\nTop 5 similar content for user {first_user_id}:")
        for content_id, similarity in similar_content:
            print(f"  Content {content_id}: {similarity:.3f}")


if __name__ == "__main__":
    main()
