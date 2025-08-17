"""
Recommendation agent using Pydantic AI with Gemini for fast story recommendations.
"""

from pydantic_ai import Agent
import json
import numpy as np
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv
import time


# Load environment variables
load_dotenv()


class RecommendationRequest(BaseModel):
    """Input schema for recommendation requests."""

    user_id: int
    user_tags: List[str]
    interaction_history: List[int]
    candidates: List[Dict[str, Any]]
    prompt_template: str


class RecommendationResponse(BaseModel):
    """Output schema for recommendation responses."""

    content_ids: List[int] = Field(description="List of 10 recommended content IDs")
    reasoning: Optional[str] = Field(
        default="", description="Brief explanation of recommendations"
    )


class RecommendationAgent:
    """Pydantic AI agent for generating story recommendations."""

    def __init__(self, model_name: str = "gemini-1.5-flash"):
        # Load environment variables
        load_dotenv()

        self.model_name = model_name

        # Configure Google API
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set")

        # Create Pydantic AI agent for recommendations using string model specification
        # This avoids potential async event loop issues with custom providers
        self.recommendation_agent = Agent(
            model=f"google-gla:{model_name}",
            output_type=RecommendationResponse,
            instructions="""You are an expert recommendation system for roleplay stories.
            Analyze the user's interests and interaction history to select the 10 best stories from the candidates.
            Prioritize stories that match the user's interests while ensuring some diversity.
            Always return exactly 10 content IDs.""",
        )

    async def generate_recommendations(
        self, request: RecommendationRequest
    ) -> RecommendationResponse:
        """Generate 10 story recommendations using the current prompt template."""

        try:
            # Prepare candidate information for the prompt
            candidates_info = self._format_candidates_for_prompt(request.candidates)

            # Format the prompt
            formatted_prompt = request.prompt_template.format(
                user_tags=", ".join(request.user_tags),
                interaction_history=", ".join(
                    map(str, request.interaction_history[-10:])
                ),  # Last 10 interactions
                candidates=candidates_info,
            )

            # Generate recommendations
            start_time = time.time()
            result = await self.recommendation_agent.run(formatted_prompt)
            generation_time = time.time() - start_time

            recommendation_response = result.output

            # Validate we have exactly 10 recommendations
            if len(recommendation_response.content_ids) != 10:
                # If not exactly 10, truncate or pad
                if len(recommendation_response.content_ids) > 10:
                    recommendation_response.content_ids = (
                        recommendation_response.content_ids[:10]
                    )
                else:
                    # Pad with random candidates if needed
                    available_ids = [c["content_id"] for c in request.candidates]
                    remaining_needed = 10 - len(recommendation_response.content_ids)

                    # Add random candidates not already selected
                    for candidate_id in available_ids:
                        if candidate_id not in recommendation_response.content_ids:
                            recommendation_response.content_ids.append(candidate_id)
                            remaining_needed -= 1
                            if remaining_needed == 0:
                                break

            print(
                f"Generated {len(recommendation_response.content_ids)} recommendations in {generation_time:.2f}s"
            )
            return recommendation_response

        except Exception as e:
            print(f"Error generating recommendations: {e}")

            # Return random fallback recommendations
            return self._fallback_random_selection(request.candidates)

    def _format_candidates_for_prompt(
        self, candidates: List[Dict[str, Any]], max_candidates: int = 50
    ) -> str:
        """Format candidate information for the prompt."""

        # Limit candidates to avoid token limits
        limited_candidates = candidates[:max_candidates]

        candidate_lines = []
        for i, candidate in enumerate(limited_candidates, 1):
            metadata = candidate.get("metadata", {})

            # Extract key information
            content_id = metadata.get("content_id", "unknown")
            title = metadata.get("title", "Unknown Title")
            character_tags = metadata.get("character_tags", "")
            narrative_tags = metadata.get("narrative_tags", "")
            engagement_score = metadata.get("engagement_score", 0)
            similarity = candidate.get("similarity", 0)

            # Format candidate info
            tags_info = []
            if character_tags:
                tags_info.append(f"Characters: {character_tags}")
            if narrative_tags:
                tags_info.append(f"Themes: {narrative_tags}")

            tags_str = " | ".join(tags_info) if tags_info else "No specific tags"

            candidate_line = f"{i}. [{content_id}] {title} (Similarity: {similarity:.3f}, Popularity: {engagement_score:.3f}) - {tags_str}"
            candidate_lines.append(candidate_line)

        return "\n".join(candidate_lines)

    def _fallback_extraction(
        self, candidates: List[Dict[str, Any]], response_text: str
    ) -> RecommendationResponse:
        """Fallback method to extract content IDs from free-form text."""

        content_ids = []
        candidate_ids = [int(c["metadata"]["content_id"]) for c in candidates]

        # Try to extract numbers that match candidate IDs
        import re

        numbers = re.findall(r"\b\d+\b", response_text)

        for num_str in numbers:
            num = int(num_str)
            if num in candidate_ids and num not in content_ids:
                content_ids.append(num)

            if len(content_ids) >= 10:
                break

        # Pad with random candidates if needed
        while len(content_ids) < 10:
            for candidate_id in candidate_ids:
                if candidate_id not in content_ids:
                    content_ids.append(candidate_id)
                    break
            else:
                break  # No more candidates available

        return RecommendationResponse(
            content_ids=content_ids[:10],
            reasoning="Fallback extraction due to parsing error",
        )

    def _fallback_random_selection(
        self, candidates: List[Dict[str, Any]]
    ) -> RecommendationResponse:
        """Fallback method for random selection when all else fails."""

        candidate_ids = [int(c["metadata"]["content_id"]) for c in candidates]

        # Select top candidates by similarity
        sorted_candidates = sorted(
            candidates, key=lambda x: x.get("similarity", 0), reverse=True
        )
        selected_ids = [
            int(c["metadata"]["content_id"]) for c in sorted_candidates[:10]
        ]

        return RecommendationResponse(
            content_ids=selected_ids,
            reasoning="Fallback random selection due to generation error",
        )


# Default prompt templates
DEFAULT_INITIAL_PROMPT = """
User Profile:
- Interests: {user_tags}
- Recent interactions: {interaction_history}

Candidate Stories:
{candidates}

Task: Select exactly 10 stories that best match this user's interests. Consider:
1. Tag overlap with user interests
2. Story popularity and engagement
3. Diversity in themes and characters
4. User's interaction patterns

Return a JSON object with 'content_ids' field containing exactly 10 content IDs as integers.
"""

IMPROVED_PROMPT_TEMPLATE = """
User Interest Analysis:
Primary interests: {user_tags}
Interaction history (recent): {interaction_history}

Available Stories:
{candidates}

Recommendation Strategy:
1. Prioritize 70% match on primary user interests
2. Include 2-3 exploration picks from related genres
3. Ensure character variety and narrative diversity
4. Consider engagement scores for quality

Select exactly 10 content IDs that optimize for user satisfaction and discovery.
Format as JSON: {{"content_ids": [id1, id2, ..., id10], "reasoning": "brief explanation"}}
"""


def main():
    """Example usage of the RecommendationAgent."""

    # Mock data for testing
    mock_request = RecommendationRequest(
        user_id=606827,
        user_tags=["naruto", "romance", "anime", "action"],
        interaction_history=[233822, 238383, 240225],
        candidates=[
            {
                "content_id": 123,
                "similarity": 0.8,
                "metadata": {
                    "content_id": 123,
                    "title": "Naruto Romance Adventure",
                    "character_tags": "naruto,sasuke,sakura",
                    "narrative_tags": "romance,action,adventure",
                    "engagement_score": 0.7,
                },
            },
            {
                "content_id": 124,
                "similarity": 0.6,
                "metadata": {
                    "content_id": 124,
                    "title": "School Life Drama",
                    "character_tags": "",
                    "narrative_tags": "school,drama,slice_of_life",
                    "engagement_score": 0.4,
                },
            },
        ]
        * 5,  # Repeat to get 10 candidates
        prompt_template=DEFAULT_INITIAL_PROMPT,
    )

    # Test the agent (requires GOOGLE_API_KEY in .env)
    try:
        agent = RecommendationAgent()
        response = agent.generate_recommendations(mock_request)

        print("Generated Recommendations:")
        print(f"Content IDs: {response.content_ids}")
        if response.reasoning:
            print(f"Reasoning: {response.reasoning}")

    except ValueError as e:
        print(f"Setup error: {e}")
        print("Please set GOOGLE_API_KEY in your .env file")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
