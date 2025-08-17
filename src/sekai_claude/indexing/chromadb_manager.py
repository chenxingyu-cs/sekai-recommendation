"""
ChromaDB management for the Sekai recommendation system.
"""

import chromadb
from chromadb.config import Settings
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import json
from pathlib import Path
from tqdm import tqdm


class ChromaDBManager:
    """Manages ChromaDB collections for the recommendation system."""

    def __init__(self, persist_directory: str = "cache/chromadb"):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = None

    def create_collection(
        self, collection_name: str = "sekai_stories", reset: bool = False
    ) -> chromadb.Collection:
        """Create or get ChromaDB collection."""

        # Delete existing collection if reset is True
        if reset:
            try:
                self.client.delete_collection(collection_name)
                print(f"Deleted existing collection: {collection_name}")
            except Exception:
                pass  # Collection doesn't exist

        # Create or get collection
        try:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},  # Use cosine similarity
            )
            print(f"Created new collection: {collection_name}")
        except Exception:
            # Collection already exists
            self.collection = self.client.get_collection(collection_name)
            print(f"Loaded existing collection: {collection_name}")

        return self.collection

    def add_content_to_collection(
        self,
        content_embeddings: Dict[int, np.ndarray],
        metadata_df: pd.DataFrame,
        batch_size: int = 100,
    ) -> None:
        """Add content embeddings and metadata to ChromaDB collection."""

        if self.collection is None:
            raise ValueError(
                "Collection not initialized. Call create_collection() first."
            )

        print(f"Adding {len(content_embeddings)} content items to ChromaDB...")

        # Prepare data for batch insertion
        ids = []
        embeddings = []
        metadatas = []
        documents = []

        for idx, row in tqdm(
            metadata_df.iterrows(), total=len(metadata_df), desc="Preparing data"
        ):
            content_id = row["content_id"]

            # Skip if no embedding available
            if content_id not in content_embeddings:
                continue

            # Prepare data
            ids.append(str(content_id))
            embeddings.append(content_embeddings[content_id].tolist())

            # Create document text (for semantic search)
            document = f"Title: {row['title']}\nIntro: {row['intro']}"
            if row["character_list_parsed"]:
                document += f"\nCharacters: {', '.join(row['character_list_parsed'])}"
            documents.append(document)

            # Prepare metadata (ChromaDB only accepts str, int, float, bool, None)
            metadata = {
                "content_id": int(content_id),
                "title": str(row["title"]),
                "character_tags": (
                    ",".join(row["character_tags"])
                    if isinstance(row["character_tags"], list)
                    else ""
                ),
                "narrative_tags": (
                    ",".join(row["narrative_tags"])
                    if isinstance(row["narrative_tags"], list)
                    else ""
                ),
                "engagement_score": (
                    float(row["engagement_score"])
                    if pd.notna(row["engagement_score"])
                    else 0.0
                ),
                "total_interactions": (
                    int(row["total_interactions"])
                    if pd.notna(row["total_interactions"])
                    else 0
                ),
                "unique_users": (
                    int(row["unique_users"]) if pd.notna(row["unique_users"]) else 0
                ),
                "num_characters": (
                    len(row["character_list_parsed"])
                    if row["character_list_parsed"]
                    else 0
                ),
                "intro_length": len(str(row["intro"])),
                "title_length": len(str(row["title"])),
            }
            metadatas.append(metadata)

        # Add to collection in batches
        for i in tqdm(range(0, len(ids), batch_size), desc="Adding to ChromaDB"):
            end_idx = min(i + batch_size, len(ids))

            batch_ids = ids[i:end_idx]
            batch_embeddings = embeddings[i:end_idx]
            batch_metadatas = metadatas[i:end_idx]
            batch_documents = documents[i:end_idx]

            self.collection.add(
                ids=batch_ids,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas,
                documents=batch_documents,
            )

        print(f"Successfully added {len(ids)} items to ChromaDB collection")

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        n_results: int = 100,
        where: Optional[Dict] = None,
        include: List[str] = ["metadatas", "documents", "distances"],
    ) -> Dict[str, Any]:
        """Perform similarity search in ChromaDB."""

        if self.collection is None:
            raise ValueError(
                "Collection not initialized. Call create_collection() first."
            )

        # Convert numpy array to list for ChromaDB
        query_embedding_list = query_embedding.tolist()

        # Perform search
        results = self.collection.query(
            query_embeddings=[query_embedding_list],
            n_results=n_results,
            where=where,
            include=include,
        )

        return results

    def filter_by_tags(
        self, user_tags: List[str], min_tag_overlap: int = 1
    ) -> Dict[str, Any]:
        """Filter content by user interest tags."""

        # Create filter condition for ChromaDB
        # This is a simplified version - ChromaDB has limited support for complex array operations
        where_conditions = []

        # Filter by engagement score (get reasonably popular content)
        where_conditions.append({"engagement_score": {"$gte": 0.05}})

        # Note: ChromaDB doesn't have great support for array intersection queries
        # In practice, you might need to implement post-filtering
        where_condition = (
            {"$and": where_conditions}
            if len(where_conditions) > 1
            else where_conditions[0] if where_conditions else None
        )

        return where_condition

    def get_candidate_content(
        self,
        user_embedding: np.ndarray,
        user_tags: List[str],
        n_candidates: int = 100,
        exclude_content_ids: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """Get candidate content for recommendation."""

        # Create filter conditions
        where_condition = self.filter_by_tags(user_tags)

        # Perform similarity search
        results = self.similarity_search(
            query_embedding=user_embedding,
            n_results=n_candidates * 2,  # Get more to allow for filtering
            where=where_condition,
        )

        # Process results
        candidates = []
        exclude_set = set(exclude_content_ids) if exclude_content_ids else set()

        for i, metadata in enumerate(results["metadatas"][0]):
            # Ensure content_id is native Python int
            content_id = int(metadata["content_id"])

            # Skip excluded content
            if content_id in exclude_set:
                continue

            # Add distance/similarity score
            distance = results["distances"][0][i]
            similarity = 1 - distance  # Convert distance to similarity

            # Create a copy of metadata with native Python types
            safe_metadata = {
                k: (int(v) if isinstance(v, (np.integer, np.int64)) else v)
                for k, v in metadata.items()
            }
            safe_metadata["content_id"] = content_id

            candidate = {
                "content_id": content_id,
                "similarity": similarity,
                "metadata": safe_metadata,
                "document": results["documents"][0][i],
            }
            candidates.append(candidate)

            # Stop when we have enough candidates
            if len(candidates) >= n_candidates:
                break

        return candidates

    def get_content_by_ids(self, content_ids: List[int]) -> Dict[str, Any]:
        """Get specific content by content IDs."""

        if self.collection is None:
            raise ValueError(
                "Collection not initialized. Call create_collection() first."
            )

        # Convert to string IDs
        string_ids = [str(cid) for cid in content_ids]

        # Get content
        results = self.collection.get(
            ids=string_ids, include=["metadatas", "documents"]
        )

        return results

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""

        if self.collection is None:
            raise ValueError(
                "Collection not initialized. Call create_collection() first."
            )

        # Get collection count
        count = self.collection.count()

        # Get sample of metadata to analyze
        sample_size = min(100, count) if count > 0 else 0

        if sample_size > 0:
            sample_results = self.collection.query(
                query_embeddings=[[0.0] * 384],  # Dummy query to get sample
                n_results=sample_size,
                include=["metadatas"],
            )
        else:
            sample_results = {"metadatas": [[]]}

        # Analyze metadata
        if sample_results["metadatas"]:
            metadatas = sample_results["metadatas"][0]

            engagement_scores = [m.get("engagement_score", 0) for m in metadatas]
            total_interactions = [m.get("total_interactions", 0) for m in metadatas]

            stats = {
                "total_content": count,
                "avg_engagement_score": (
                    np.mean(engagement_scores) if engagement_scores else 0
                ),
                "max_engagement_score": (
                    np.max(engagement_scores) if engagement_scores else 0
                ),
                "avg_total_interactions": (
                    np.mean(total_interactions) if total_interactions else 0
                ),
                "max_total_interactions": (
                    np.max(total_interactions) if total_interactions else 0
                ),
            }
        else:
            stats = {"total_content": count}

        return stats

    def clear_collection(self) -> None:
        """Clear all data from the collection."""
        if self.collection is None:
            raise ValueError(
                "Collection not initialized. Call create_collection() first."
            )

        # Get all IDs
        all_results = self.collection.get()
        if all_results["ids"]:
            self.collection.delete(ids=all_results["ids"])
            print("Collection cleared successfully")
        else:
            print("Collection is already empty")


def main():
    """Example usage of ChromaDBManager."""
    from sekai_claude.utils.data_loader import DataLoader
    from sekai_claude.indexing.embeddings import EmbeddingGenerator

    # Load and preprocess data
    loader = DataLoader()
    users_df, contents_df, interactions_df = loader.load_data()
    users_df = loader.preprocess_users()
    contents_df = loader.preprocess_contents()

    # Generate embeddings
    embedder = EmbeddingGenerator()
    content_embeddings = embedder.generate_content_embeddings(contents_df)
    user_embeddings = embedder.generate_user_embeddings(users_df)
    metadata_df = embedder.compute_content_metadata(contents_df, interactions_df)

    # Initialize ChromaDB
    chroma_manager = ChromaDBManager()
    collection = chroma_manager.create_collection(reset=True)

    # Add content to collection
    chroma_manager.add_content_to_collection(content_embeddings, metadata_df)

    # Get collection statistics
    stats = chroma_manager.get_collection_stats()
    print(f"\nCollection Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    # Example recommendation query
    if len(user_embeddings) > 0:
        first_user_id = list(user_embeddings.keys())[0]
        user_embedding = user_embeddings[first_user_id]
        user_tags = users_df[users_df["user_id"] == first_user_id][
            "interest_tags_list"
        ].iloc[0]

        candidates = chroma_manager.get_candidate_content(
            user_embedding=user_embedding,
            user_tags=user_tags[:5],  # Use first 5 tags
            n_candidates=10,
        )

        print(f"\nTop 10 candidates for user {first_user_id}:")
        for i, candidate in enumerate(candidates, 1):
            print(
                f"  {i}. Content {candidate['content_id']}: {candidate['similarity']:.3f} - {candidate['metadata']['title']}"
            )


if __name__ == "__main__":
    main()
