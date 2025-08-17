"""
Data loading and preprocessing utilities for the Sekai recommendation system.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import ast
from pathlib import Path


class DataLoader:
    """Handles loading and preprocessing of the Sekai dataset."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.users_df = None
        self.contents_df = None
        self.interactions_df = None

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load all CSV files into DataFrames."""

        # Load users data
        self.users_df = pd.read_csv(self.data_dir / "users.csv")

        # Load contents data
        self.contents_df = pd.read_csv(self.data_dir / "contents.csv")

        # Load interactions data
        self.interactions_df = pd.read_csv(self.data_dir / "interactions.csv")

        return self.users_df, self.contents_df, self.interactions_df

    def preprocess_users(self) -> pd.DataFrame:
        """Preprocess user data by parsing interest tags."""
        if self.users_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        # Parse comma-separated tags into lists
        self.users_df["interest_tags_list"] = self.users_df["user_interest_tags"].apply(
            lambda x: [tag.strip() for tag in x.split(",") if tag.strip()]
        )

        # Count number of interests per user
        self.users_df["num_interests"] = self.users_df["interest_tags_list"].apply(len)

        return self.users_df

    def preprocess_contents(self) -> pd.DataFrame:
        """Preprocess content data by extracting features."""
        if self.contents_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        # Parse character lists (handle NaN values)
        self.contents_df["character_list_parsed"] = self.contents_df[
            "character_list"
        ].apply(
            lambda x: [
                char.strip()
                for char in str(x).split(",")
                if char.strip() and str(x) != "nan"
            ]
        )

        # Count characters per story
        self.contents_df["num_characters"] = self.contents_df[
            "character_list_parsed"
        ].apply(len)

        # Calculate text lengths
        self.contents_df["intro_length"] = self.contents_df["intro"].apply(len)
        self.contents_df["title_length"] = self.contents_df["title"].apply(len)

        return self.contents_df

    def preprocess_interactions(self) -> pd.DataFrame:
        """Preprocess interaction data and compute engagement metrics."""
        if self.interactions_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        # Compute engagement statistics per content
        content_stats = (
            self.interactions_df.groupby("content_id")
            .agg({"interaction_count": ["sum", "mean", "count"], "user_id": "nunique"})
            .round(2)
        )

        # Flatten column names
        content_stats.columns = [
            "total_interactions",
            "avg_interactions",
            "num_users",
            "unique_users",
        ]
        content_stats = content_stats.reset_index()

        # Compute engagement statistics per user
        user_stats = (
            self.interactions_df.groupby("user_id")
            .agg(
                {"interaction_count": ["sum", "mean", "count"], "content_id": "nunique"}
            )
            .round(2)
        )

        # Flatten column names
        user_stats.columns = [
            "total_interactions",
            "avg_interactions",
            "num_contents",
            "unique_contents",
        ]
        user_stats = user_stats.reset_index()

        # Store computed statistics
        self.content_engagement = content_stats
        self.user_engagement = user_stats

        return self.interactions_df

    def get_user_interaction_history(self, user_id: int) -> List[int]:
        """Get list of content_ids that a user has interacted with."""
        if self.interactions_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        user_interactions = self.interactions_df[
            self.interactions_df["user_id"] == user_id
        ]
        # Convert numpy int64 to native Python int
        return [
            int(content_id) for content_id in user_interactions["content_id"].tolist()
        ]

    def get_content_popularity_score(self, content_id: int) -> float:
        """Get normalized popularity score for a content."""
        if self.content_engagement is None:
            self.preprocess_interactions()

        content_row = self.content_engagement[
            self.content_engagement["content_id"] == content_id
        ]
        if content_row.empty:
            return 0.0

        # Normalize by max total interactions
        max_interactions = self.content_engagement["total_interactions"].max()
        return content_row["total_interactions"].iloc[0] / max_interactions

    def extract_character_tags(self, character_list: List[str]) -> List[str]:
        """Extract character-based tags from character list."""
        # This is a simplified version - in practice, you might want more sophisticated NLP
        character_tags = []
        for char in character_list:
            # Extract obvious character indicators
            char_lower = char.lower()
            if any(
                anime in char_lower
                for anime in ["naruto", "genshin", "demon slayer", "my hero"]
            ):
                character_tags.append(char_lower)

        return character_tags

    def extract_narrative_tags(self, intro: str) -> List[str]:
        """Extract narrative/theme tags from story intro using simple keyword matching."""
        intro_lower = intro.lower()
        narrative_tags = []

        # Define theme keywords
        theme_keywords = {
            "romance": ["love", "romance", "romantic", "dating", "relationship"],
            "action": ["fight", "battle", "combat", "attack", "power"],
            "comedy": ["funny", "laugh", "joke", "humor", "comedy"],
            "drama": ["dramatic", "tension", "conflict", "emotional"],
            "school": ["school", "classroom", "student", "teacher", "class"],
            "supernatural": ["supernatural", "magic", "power", "ability", "demon"],
            "slice_of_life": ["daily", "everyday", "normal", "casual", "peaceful"],
        }

        # Extract matching themes
        for theme, keywords in theme_keywords.items():
            if any(keyword in intro_lower for keyword in keywords):
                narrative_tags.append(theme)

        return narrative_tags

    def get_dataset_summary(self) -> Dict[str, Any]:
        """Get summary statistics of the loaded dataset."""
        if any(
            df is None for df in [self.users_df, self.contents_df, self.interactions_df]
        ):
            raise ValueError("Data not loaded. Call load_data() first.")

        return {
            "num_users": len(self.users_df),
            "num_contents": len(self.contents_df),
            "num_interactions": len(self.interactions_df),
            "avg_interests_per_user": (
                self.users_df["num_interests"].mean()
                if "num_interests" in self.users_df.columns
                else 0
            ),
            "avg_characters_per_story": (
                self.contents_df["num_characters"].mean()
                if "num_characters" in self.contents_df.columns
                else 0
            ),
            "total_interaction_count": self.interactions_df["interaction_count"].sum(),
            "avg_interactions_per_user": self.interactions_df.groupby("user_id")[
                "interaction_count"
            ]
            .sum()
            .mean(),
        }


def main():
    """Example usage of the DataLoader."""
    loader = DataLoader()

    # Load data
    users_df, contents_df, interactions_df = loader.load_data()
    print("Data loaded successfully!")

    # Preprocess data
    users_df = loader.preprocess_users()
    contents_df = loader.preprocess_contents()
    interactions_df = loader.preprocess_interactions()
    print("Data preprocessed successfully!")

    # Print summary
    summary = loader.get_dataset_summary()
    print("\nDataset Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    # Example: Get user interaction history
    if len(users_df) > 0:
        first_user_id = users_df["user_id"].iloc[0]
        history = loader.get_user_interaction_history(first_user_id)
        print(f"\nUser {first_user_id} interaction history: {history[:5]}...")


if __name__ == "__main__":
    main()
