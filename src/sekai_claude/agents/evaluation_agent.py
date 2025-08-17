"""
Evaluation agent using Pydantic AI with Gemini for ground truth generation and recommendation scoring.
"""

from pydantic_ai import Agent
import numpy as np
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv


# Load environment variables
load_dotenv()


class EvaluationRequest(BaseModel):
    """Input schema for evaluation requests."""

    user_id: int
    user_profile: Dict[str, Any]
    all_stories: List[Dict[str, Any]]
    recommendations: List[int]
    ground_truth: Optional[List[int]] = None


class EvaluationMetrics(BaseModel):
    """Evaluation metrics output."""

    semantic_similarity: float = Field(
        description="Cosine similarity between recommended and ideal embeddings"
    )
    tag_coverage: float = Field(
        description="Percentage of user tags covered by recommendations"
    )
    diversity_score: float = Field(
        description="Diversity score of recommendations (1 = max diversity)"
    )
    engagement_prediction: float = Field(description="Predicted engagement score")
    composite_score: float = Field(description="Weighted composite score")
    detailed_feedback: str = Field(
        description="Detailed analysis and improvement suggestions"
    )


class GroundTruthResponse(BaseModel):
    """Ground truth generation response."""

    ideal_content_ids: List[int] = Field(
        description="List of 10 ideal content IDs for this user"
    )
    reasoning: str = Field(description="Detailed reasoning for these selections")


class EvaluationAgent:
    """Pydantic AI agent for evaluation and ground truth generation."""

    def __init__(self, model_name: str = "gemini-1.5-pro"):
        # Load environment variables
        load_dotenv()

        self.model_name = model_name

        # Configure Google API
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set")

        # Create Pydantic AI agent for ground truth generation using string model specification
        # This avoids potential async event loop issues with custom providers
        self.ground_truth_agent = Agent(
            model=f"google-gla:{model_name}",
            output_type=GroundTruthResponse,
            instructions="""You are an expert content curator for roleplay stories.
            Generate the 10 IDEAL story recommendations for a given user.
            Consider perfect alignment with user's interests, high-quality content,
            appropriate variety, and optimal balance of familiar and new themes.
            Always provide detailed reasoning for your selections.""",
        )

        # Metric weights for composite score
        self.metric_weights = {
            "semantic_similarity": 0.4,
            "tag_coverage": 0.3,
            "diversity_score": 0.2,
            "engagement_prediction": 0.1,
        }

    async def generate_ground_truth(
        self, user_profile: Dict[str, Any], all_stories: List[Dict[str, Any]]
    ) -> GroundTruthResponse:
        """Generate ideal recommendations for a user (ground truth)."""

        # Format user profile
        user_info = self._format_user_profile(user_profile)

        # Format stories (limit to avoid token limits)
        stories_info = self._format_stories_for_evaluation(all_stories, max_stories=100)

        prompt = f"""
        User Profile:
        {user_info}
        
        Available Stories:
        {stories_info}
        
        Task: Select the 10 stories that would provide the BEST experience for this user. Consider:
        1. Perfect alignment with user's stated interests
        2. High-quality, engaging content
        3. Appropriate variety and exploration opportunities
        4. Optimal balance of familiar and new themes
        
        Provide detailed reasoning for your selections. The content IDs should be integers.
        """

        try:
            result = await self.ground_truth_agent.run(prompt)
            return result.output

        except Exception as e:
            print(f"Error generating ground truth: {e}")

            # Fallback: select top stories by engagement and tag match
            return self._fallback_ground_truth(user_profile, all_stories)

    async def evaluate_recommendations(
        self, request: EvaluationRequest
    ) -> EvaluationMetrics:
        """Evaluate recommendations against ground truth or ideal standards."""

        # Generate ground truth if not provided
        if request.ground_truth is None:
            gt_response = await self.generate_ground_truth(
                request.user_profile, request.all_stories
            )
            ground_truth = gt_response.ideal_content_ids
        else:
            ground_truth = request.ground_truth

        # Get recommended and ideal stories
        recommended_stories = [
            s
            for s in request.all_stories
            if s["metadata"]["content_id"] in request.recommendations
        ]
        ideal_stories = [
            s
            for s in request.all_stories
            if s["metadata"]["content_id"] in ground_truth
        ]

        print(f"Length of Recommended stories: {len(recommended_stories)}")
        print(f"Length of Ideal stories: {len(ideal_stories)}")
        print(f"Length of ALL stories: {len(request.all_stories)}")

        # Calculate individual metrics
        semantic_sim = self._calculate_semantic_similarity(
            recommended_stories, ideal_stories
        )
        tag_coverage = self._calculate_tag_coverage(
            request.user_profile, recommended_stories
        )
        diversity = self._calculate_diversity_score(recommended_stories)
        engagement = self._calculate_engagement_prediction(recommended_stories)

        # Calculate composite score
        composite = (
            self.metric_weights["semantic_similarity"] * semantic_sim
            + self.metric_weights["tag_coverage"] * tag_coverage
            + self.metric_weights["diversity_score"] * diversity
            + self.metric_weights["engagement_prediction"] * engagement
        )

        # Generate detailed feedback
        feedback = self._generate_detailed_feedback(
            request.user_profile,
            recommended_stories,
            ideal_stories,
            semantic_sim,
            tag_coverage,
            diversity,
            engagement,
        )

        return EvaluationMetrics(
            semantic_similarity=semantic_sim,
            tag_coverage=tag_coverage,
            diversity_score=diversity,
            engagement_prediction=engagement,
            composite_score=composite,
            detailed_feedback=feedback,
        )

    def _format_user_profile(self, user_profile: Dict[str, Any]) -> str:
        """Format user profile for prompt."""

        lines = []
        lines.append(f"User ID: {user_profile.get('user_id', 'unknown')}")

        if "interest_tags" in user_profile:
            lines.append(f"Interests: {', '.join(user_profile['interest_tags'])}")

        if "interaction_history" in user_profile:
            lines.append(
                f"Previous interactions: {user_profile['interaction_history']}"
            )

        if "preferences" in user_profile:
            lines.append(f"Preferences: {user_profile['preferences']}")

        return "\n".join(lines)

    def _format_stories_for_evaluation(
        self, stories: List[Dict[str, Any]], max_stories: int = 100
    ) -> str:
        """Format stories for evaluation prompt."""

        # Sort by engagement score and take top stories
        sorted_stories = sorted(
            stories,
            key=lambda x: x["metadata"].get("engagement_score", 0),
            reverse=True,
        )
        limited_stories = sorted_stories[:max_stories]

        story_lines = []
        for i, story in enumerate(limited_stories, 1):
            metadata = story["metadata"]

            content_id = metadata.get("content_id", "unknown")
            title = metadata.get("title", "Unknown Title")
            character_tags = metadata.get("character_tags", "")
            narrative_tags = metadata.get("narrative_tags", "")
            engagement_score = metadata.get("engagement_score", 0)

            tags_info = []
            if character_tags:
                tags_info.append(f"Characters: {character_tags}")
            if narrative_tags:
                tags_info.append(f"Themes: {narrative_tags}")

            tags_str = " | ".join(tags_info) if tags_info else "No specific tags"

            story_line = f"{i}. [{content_id}] {title} (Engagement: {engagement_score:.3f}) - {tags_str}"
            story_lines.append(story_line)

        return "\n".join(story_lines)

    def _calculate_semantic_similarity(
        self, recommended_stories: List[Dict], ideal_stories: List[Dict]
    ) -> float:
        """Calculate semantic similarity between recommended and ideal stories."""

        if not recommended_stories or not ideal_stories:
            return 0.0

        # For now, use a simplified approach based on tag overlap
        # In a full implementation, you'd use the actual embeddings

        rec_tags = set()
        ideal_tags = set()

        for story in recommended_stories:
            metadata = story["metadata"]
            if metadata.get("character_tags"):
                rec_tags.update(metadata["character_tags"].split(","))
            if metadata.get("narrative_tags"):
                rec_tags.update(metadata["narrative_tags"].split(","))

        for story in ideal_stories:
            metadata = story["metadata"]
            if metadata.get("character_tags"):
                ideal_tags.update(metadata["character_tags"].split(","))
            if metadata.get("narrative_tags"):
                ideal_tags.update(metadata["narrative_tags"].split(","))

        if not rec_tags or not ideal_tags:
            return 0.0

        intersection = len(rec_tags.intersection(ideal_tags))
        union = len(rec_tags.union(ideal_tags))

        return intersection / union if union > 0 else 0.0

    def _calculate_tag_coverage(
        self, user_profile: Dict[str, Any], recommended_stories: List[Dict]
    ) -> float:
        """Calculate how well recommendations cover user's interest tags."""

        user_tags = set(user_profile.get("interest_tags", []))
        if not user_tags:
            return 1.0  # No tags to cover

        covered_tags = set()

        for story in recommended_stories:
            metadata = story["metadata"]
            story_tags = set()

            if metadata.get("character_tags"):
                story_tags.update(metadata["character_tags"].split(","))
            if metadata.get("narrative_tags"):
                story_tags.update(metadata["narrative_tags"].split(","))

            covered_tags.update(story_tags.intersection(user_tags))

        return len(covered_tags) / len(user_tags)

    def _calculate_diversity_score(self, recommended_stories: List[Dict]) -> float:
        """Calculate diversity score of recommendations."""

        if len(recommended_stories) < 2:
            return 1.0

        # Calculate diversity based on unique tags
        all_tags = set()
        story_tag_sets = []

        for story in recommended_stories:
            metadata = story["metadata"]
            story_tags = set()

            if metadata.get("character_tags"):
                story_tags.update(metadata["character_tags"].split(","))
            if metadata.get("narrative_tags"):
                story_tags.update(metadata["narrative_tags"].split(","))

            story_tag_sets.append(story_tags)
            all_tags.update(story_tags)

        if not all_tags:
            return 0.0

        # Calculate average pairwise diversity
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

    def _calculate_engagement_prediction(
        self, recommended_stories: List[Dict]
    ) -> float:
        """Calculate predicted engagement score for recommendations."""

        if not recommended_stories:
            return 0.0

        engagement_scores = [
            story["metadata"].get("engagement_score", 0)
            for story in recommended_stories
        ]

        return np.mean(engagement_scores)

    def _generate_detailed_feedback(
        self,
        user_profile: Dict,
        recommended_stories: List[Dict],
        ideal_stories: List[Dict],
        semantic_sim: float,
        tag_coverage: float,
        diversity: float,
        engagement: float,
    ) -> str:
        """Generate detailed feedback about the recommendations."""

        feedback_parts = []

        # Overall assessment
        composite = (
            self.metric_weights["semantic_similarity"] * semantic_sim
            + self.metric_weights["tag_coverage"] * tag_coverage
            + self.metric_weights["diversity_score"] * diversity
            + self.metric_weights["engagement_prediction"] * engagement
        )

        if composite >= 0.8:
            feedback_parts.append(
                "EXCELLENT recommendations with strong alignment to user preferences."
            )
        elif composite >= 0.6:
            feedback_parts.append("GOOD recommendations with room for improvement.")
        elif composite >= 0.4:
            feedback_parts.append(
                "FAIR recommendations needing significant improvement."
            )
        else:
            feedback_parts.append("POOR recommendations requiring major revision.")

        # Specific metric feedback
        if tag_coverage < 0.5:
            feedback_parts.append(
                f"LOW tag coverage ({tag_coverage:.2f}) - recommendations miss key user interests."
            )

        if diversity < 0.3:
            feedback_parts.append(
                f"LOW diversity ({diversity:.2f}) - recommendations are too similar."
            )
        elif diversity > 0.8:
            feedback_parts.append(
                f"HIGH diversity ({diversity:.2f}) - may lack focus on user preferences."
            )

        if engagement < 0.3:
            feedback_parts.append(
                f"LOW engagement prediction ({engagement:.2f}) - selected less popular content."
            )

        # Improvement suggestions
        feedback_parts.append("\nSUGGESTIONS FOR IMPROVEMENT:")

        if tag_coverage < 0.7:
            feedback_parts.append("- Better match user's primary interest tags")

        if semantic_sim < 0.5:
            feedback_parts.append(
                "- Improve semantic alignment with ideal recommendations"
            )

        if diversity < 0.4:
            feedback_parts.append("- Include more variety in themes and characters")
        elif diversity > 0.7:
            feedback_parts.append("- Focus more on user's core interests")

        return "\n".join(feedback_parts)

    def _fallback_ground_truth(
        self, user_profile: Dict[str, Any], all_stories: List[Dict[str, Any]]
    ) -> GroundTruthResponse:
        """Fallback ground truth generation when LLM fails."""

        user_tags = set(user_profile.get("interest_tags", []))

        # Score stories based on tag match and engagement
        scored_stories = []
        for story in all_stories:
            metadata = story["metadata"]
            story_tags = set()

            if metadata.get("character_tags"):
                story_tags.update(metadata["character_tags"].split(","))
            if metadata.get("narrative_tags"):
                story_tags.update(metadata["narrative_tags"].split(","))

            tag_match = (
                len(story_tags.intersection(user_tags)) / len(user_tags)
                if user_tags
                else 0
            )
            engagement = metadata.get("engagement_score", 0)

            score = 0.7 * tag_match + 0.3 * engagement
            scored_stories.append((score, metadata["content_id"]))

        # Select top 10
        scored_stories.sort(reverse=True)
        top_ids = [cid for _, cid in scored_stories[:10]]

        return GroundTruthResponse(
            ideal_content_ids=top_ids,
            reasoning="Fallback selection based on tag match and engagement scores",
        )


async def main():
    """Example usage of the EvaluationAgent."""

    # Mock data for testing
    mock_user_profile = {
        "user_id": 606827,
        "interest_tags": ["naruto", "romance", "anime", "action"],
        "interaction_history": [233822, 238383, 240225],
    }

    mock_stories = [
        {
            "metadata": {
                "content_id": 123,
                "title": "Naruto Romance Adventure",
                "character_tags": "naruto,sasuke,sakura",
                "narrative_tags": "romance,action,adventure",
                "engagement_score": 0.7,
            }
        },
        {
            "metadata": {
                "content_id": 124,
                "title": "School Life Drama",
                "character_tags": "",
                "narrative_tags": "school,drama,slice_of_life",
                "engagement_score": 0.4,
            }
        },
    ] * 10  # Repeat to get more stories

    mock_request = EvaluationRequest(
        user_id=606827,
        user_profile=mock_user_profile,
        all_stories=mock_stories,
        recommendations=[
            123,
            124,
            123,
            124,
            123,
            124,
            123,
            124,
            123,
            124,
        ],  # Mock recommendations
    )

    # Test the agent (requires GOOGLE_API_KEY in .env)
    try:
        agent = EvaluationAgent()

        # Test ground truth generation
        print("Generating ground truth...")
        gt_response = await agent.generate_ground_truth(mock_user_profile, mock_stories)
        print(f"Ground truth IDs: {gt_response.ideal_content_ids}")
        print(f"Reasoning: {gt_response.reasoning[:100]}...")

        # Test evaluation
        print("\nEvaluating recommendations...")
        evaluation = await agent.evaluate_recommendations(mock_request)

        print(f"Semantic similarity: {evaluation.semantic_similarity:.3f}")
        print(f"Tag coverage: {evaluation.tag_coverage:.3f}")
        print(f"Diversity score: {evaluation.diversity_score:.3f}")
        print(f"Engagement prediction: {evaluation.engagement_prediction:.3f}")
        print(f"Composite score: {evaluation.composite_score:.3f}")
        print(f"Feedback: {evaluation.detailed_feedback[:100]}...")

    except ValueError as e:
        print(f"Setup error: {e}")
        print("Please set GOOGLE_API_KEY in your .env file")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
