"""
Prompt optimization agent for iteratively improving recommendation prompts.
"""

from pydantic_ai import Agent
import json
from typing import List, Dict, Any
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv


# Load environment variables
load_dotenv()


class OptimizationRequest(BaseModel):
    """Input schema for prompt optimization requests."""

    current_prompt: str
    evaluation_history: List[Dict[str, Any]]
    failure_patterns: List[str]
    target_metrics: Dict[str, float]


class OptimizationResponse(BaseModel):
    """Output schema for prompt optimization."""

    optimized_prompt: str = Field(description="The improved prompt template")
    changes_made: List[str] = Field(
        description="List of specific changes and rationale"
    )
    expected_improvements: List[str] = Field(description="Expected metric improvements")


class PromptOptimizer:
    """Agent for optimizing recommendation prompts based on evaluation feedback."""

    def __init__(self, model_name: str = "gemini-1.5-flash"):
        # Load environment variables
        load_dotenv()

        self.model_name = model_name

        # Configure Google API
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set")

        # Create Pydantic AI agents using string model specification
        # This avoids potential async event loop issues with custom providers
        self.optimization_agent = Agent(
            model=f"google-gla:{model_name}",
            output_type=OptimizationResponse,
            instructions="""You are an expert prompt engineer optimizing recommendation system prompts.
            Improve prompts based on performance analysis and failure patterns.
            Maintain core structure while addressing weaknesses and improving specific metrics.
            Always provide complete, actionable responses.""",
        )

        # Create agent for prompt variations
        self.variation_agent = Agent(
            model=f"google-gla:{model_name}",
            output_type=str,
            instructions="""Create modified versions of recommendation prompts based on specific strategies.
            Maintain core functionality while implementing the requested changes.""",
        )

        # Common optimization patterns
        self.optimization_strategies = {
            "low_tag_coverage": [
                "Add explicit tag weighting instructions",
                "Include tag prioritization in prompt",
                "Add examples of good tag matching",
            ],
            "low_diversity": [
                "Add diversity requirements to prompt",
                "Include instructions for varied genre selection",
                "Add explicit variety constraints",
            ],
            "low_semantic_similarity": [
                "Improve user preference modeling",
                "Add more detailed candidate analysis instructions",
                "Include semantic matching guidance",
            ],
            "low_engagement": [
                "Add popularity weighting instructions",
                "Include engagement score consideration",
                "Add quality indicators to selection criteria",
            ],
        }

    async def optimize_prompt(
        self, request: OptimizationRequest
    ) -> OptimizationResponse:
        """Optimize a prompt based on evaluation history and failure patterns."""

        try:
            # Analyze evaluation history to identify improvement opportunities
            analysis = self._analyze_evaluation_history(request.evaluation_history)

            # Identify specific failure patterns
            failure_analysis = self._analyze_failure_patterns(request.failure_patterns)

            # Generate optimization suggestions
            optimization_suggestions = self._generate_optimization_suggestions(
                analysis, failure_analysis, request.target_metrics
            )

            # Format the optimization prompt
            optimization_prompt = self._create_optimization_prompt(
                request.current_prompt,
                analysis,
                optimization_suggestions,
                request.target_metrics,
            )

            # print(f"Optimization prompt: {optimization_prompt}")

            # Generate optimized prompt
            result = await self.optimization_agent.run(optimization_prompt)
            return result.output

        except Exception as e:
            print(f"Error optimizing prompt: {e}")

            raise e

    def _analyze_evaluation_history(
        self, evaluation_history: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyze evaluation history to identify trends and weaknesses."""

        if not evaluation_history:
            return {"trends": [], "weaknesses": [], "strengths": []}

        # Extract metrics from history
        metrics_over_time = {
            "semantic_similarity": [],
            "tag_coverage": [],
            "diversity_score": [],
            "engagement_prediction": [],
            "composite_score": [],
        }

        for eval_result in evaluation_history:
            for metric in metrics_over_time.keys():
                if metric in eval_result:
                    metrics_over_time[metric].append(eval_result[metric])

        # Identify trends
        trends = []
        weaknesses = []
        strengths = []

        for metric, values in metrics_over_time.items():
            if len(values) >= 2:
                recent_avg = sum(values[-2:]) / 2
                overall_avg = sum(values) / len(values)

                if recent_avg > overall_avg * 1.1:
                    trends.append(f"{metric} improving")
                elif recent_avg < overall_avg * 0.9:
                    trends.append(f"{metric} declining")

                if recent_avg < 0.5:
                    weaknesses.append(metric)
                elif recent_avg > 0.7:
                    strengths.append(metric)

        return {
            "trends": trends,
            "weaknesses": weaknesses,
            "strengths": strengths,
            "metrics_history": metrics_over_time,
        }

    def _analyze_failure_patterns(
        self, failure_patterns: List[str]
    ) -> Dict[str, List[str]]:
        """Analyze failure patterns to identify specific improvement areas."""

        categorized_failures = {
            "tag_matching": [],
            "diversity_issues": [],
            "quality_problems": [],
            "format_issues": [],
            "other": [],
        }

        for pattern in failure_patterns:
            pattern_lower = pattern.lower()

            if any(word in pattern_lower for word in ["tag", "interest", "preference"]):
                categorized_failures["tag_matching"].append(pattern)
            elif any(
                word in pattern_lower for word in ["diversity", "variety", "similar"]
            ):
                categorized_failures["diversity_issues"].append(pattern)
            elif any(
                word in pattern_lower for word in ["quality", "engagement", "popular"]
            ):
                categorized_failures["quality_problems"].append(pattern)
            elif any(word in pattern_lower for word in ["format", "json", "output"]):
                categorized_failures["format_issues"].append(pattern)
            else:
                categorized_failures["other"].append(pattern)

        return categorized_failures

    def _generate_optimization_suggestions(
        self,
        analysis: Dict[str, Any],
        failure_analysis: Dict[str, List[str]],
        target_metrics: Dict[str, float],
    ) -> List[str]:
        """Generate specific optimization suggestions based on analysis."""

        suggestions = []

        # Address weaknesses identified in analysis
        for weakness in analysis["weaknesses"]:
            if weakness in self.optimization_strategies:
                suggestions.extend(self.optimization_strategies[weakness])

        # Address failure patterns
        if failure_analysis["tag_matching"]:
            suggestions.append(
                "Improve tag matching instructions with explicit weighting"
            )

        if failure_analysis["diversity_issues"]:
            suggestions.append("Add specific diversity requirements and constraints")

        if failure_analysis["quality_problems"]:
            suggestions.append("Include quality and engagement score considerations")

        if failure_analysis["format_issues"]:
            suggestions.append("Strengthen output format requirements and examples")

        # Address target metrics
        for metric, target in target_metrics.items():
            current_avg = 0
            if analysis["metrics_history"].get(metric):
                current_avg = sum(analysis["metrics_history"][metric]) / len(
                    analysis["metrics_history"][metric]
                )

            if current_avg < target:
                if metric == "tag_coverage" and current_avg < target:
                    suggestions.append(
                        f"Improve tag coverage from {current_avg:.2f} to {target:.2f}"
                    )
                elif metric == "diversity_score" and current_avg < target:
                    suggestions.append(
                        f"Increase diversity from {current_avg:.2f} to {target:.2f}"
                    )

        return list(set(suggestions))  # Remove duplicates

    def _create_optimization_prompt(
        self,
        current_prompt: str,
        analysis: Dict[str, Any],
        suggestions: List[str],
        target_metrics: Dict[str, float],
    ) -> str:
        """Create the prompt for the LLM to optimize the recommendation prompt."""

        prompt = f"""
You are an expert prompt engineer optimizing recommendation system prompts. Your task is to improve the current prompt based on performance analysis and failure patterns.

CURRENT PROMPT:
{current_prompt}

PERFORMANCE ANALYSIS:
- Trends: {', '.join(analysis['trends'])}
- Weaknesses: {', '.join(analysis['weaknesses'])}
- Strengths: {', '.join(analysis['strengths'])}

TARGET METRICS:
{json.dumps(target_metrics, indent=2)}

OPTIMIZATION SUGGESTIONS:
{chr(10).join(f"- {suggestion}" for suggestion in suggestions)}

OPTIMIZATION GOALS:
1. Maintain the prompt's core structure and formatting requirements
2. Address identified weaknesses while preserving strengths
3. Improve specific metrics that are below targets
4. Make instructions more precise and actionable
5. Add examples or constraints where helpful

Generate an improved prompt that addresses these issues while maintaining effectiveness.

CRITICAL: You must respond with a valid JSON object in exactly this format:
{{
  "optimized_prompt": "The complete improved prompt text",
  "changes_made": ["First change and rationale", "Second change and rationale", ...],
  "expected_improvements": ["Expected improvement 1", "Expected improvement 2", ...]
}}

IMPORTANT CONSTRAINTS:
- Do not include any text before or after the JSON object
- Keep responses concise but complete
- Ensure the optimized_prompt field contains the full prompt text
- All three fields are required and must be valid JSON
- Do not truncate the response - complete the entire JSON object
"""

        return prompt

    def _fallback_optimization(
        self, request: OptimizationRequest
    ) -> OptimizationResponse:
        """Fallback optimization when LLM optimization fails."""

        current_prompt = request.current_prompt
        changes_made = []
        expected_improvements = []

        # Apply basic improvements based on common patterns
        optimized_prompt = current_prompt

        # Add tag weighting if missing
        if "weight" not in optimized_prompt.lower():
            optimized_prompt += "\n\nPrioritize stories that match the user's primary interests with higher weight."
            changes_made.append("Added tag weighting instruction")
            expected_improvements.append("Improved tag coverage")

        # Add diversity requirement if missing
        if (
            "diversity" not in optimized_prompt.lower()
            and "variety" not in optimized_prompt.lower()
        ):
            optimized_prompt += (
                "\nEnsure variety in themes and characters across selections."
            )
            changes_made.append("Added diversity requirement")
            expected_improvements.append("Increased diversity score")

        # Add engagement consideration if missing
        if (
            "engagement" not in optimized_prompt.lower()
            and "popular" not in optimized_prompt.lower()
        ):
            optimized_prompt += (
                "\nConsider story popularity and engagement scores for quality."
            )
            changes_made.append("Added engagement consideration")
            expected_improvements.append("Better engagement prediction")

        # Strengthen output format if needed
        if "json" not in optimized_prompt.lower():
            optimized_prompt += (
                "\nReturn ONLY a valid JSON object with the required fields."
            )
            changes_made.append("Strengthened output format requirements")
            expected_improvements.append("Improved output consistency")

        return OptimizationResponse(
            optimized_prompt=optimized_prompt,
            changes_made=(
                changes_made
                if changes_made
                else ["No major changes - prompt appears adequate"]
            ),
            expected_improvements=(
                expected_improvements
                if expected_improvements
                else ["Marginal improvements expected"]
            ),
        )

    async def suggest_prompt_variations(
        self, base_prompt: str, num_variations: int = 3
    ) -> List[str]:
        """Generate multiple prompt variations for A/B testing."""

        variation_strategies = [
            "Make the prompt more detailed and specific",
            "Simplify the prompt while keeping key requirements",
            "Add more examples and constraints",
            "Focus more on user preference modeling",
            "Emphasize diversity and exploration",
        ]

        variations = []

        for i in range(min(num_variations, len(variation_strategies))):
            strategy = variation_strategies[i]

            variation_prompt = f"""
Take this recommendation prompt and modify it using this strategy: {strategy}

Original prompt:
{base_prompt}

Create a variation that implements this strategy while maintaining the core functionality.
Return only the modified prompt without explanation.
"""

            try:
                result = await self.variation_agent.run(variation_prompt)
                variations.append(result.output.strip())

            except Exception as e:
                print(f"Error generating variation {i+1}: {e}")
                # Use fallback variation
                variations.append(f"{base_prompt}\n\n# Variation {i+1}: {strategy}")

        return variations


async def main():
    """Example usage of the PromptOptimizer."""

    # Mock optimization request
    mock_request = OptimizationRequest(
        current_prompt="""
User interests: {user_tags}
Candidates: {candidates}
Select 10 stories that match the user's interests.
Return JSON with content_ids field.
""",
        evaluation_history=[
            {
                "semantic_similarity": 0.4,
                "tag_coverage": 0.3,
                "diversity_score": 0.6,
                "engagement_prediction": 0.5,
                "composite_score": 0.45,
            },
            {
                "semantic_similarity": 0.45,
                "tag_coverage": 0.35,
                "diversity_score": 0.55,
                "engagement_prediction": 0.55,
                "composite_score": 0.48,
            },
        ],
        failure_patterns=[
            "Low tag coverage in recommendations",
            "Missing user's primary interests",
            "Too focused on popular content",
        ],
        target_metrics={
            "semantic_similarity": 0.7,
            "tag_coverage": 0.8,
            "diversity_score": 0.6,
            "engagement_prediction": 0.6,
            "composite_score": 0.75,
        },
    )

    # Test the optimizer (requires GOOGLE_API_KEY in .env)
    try:
        optimizer = PromptOptimizer()

        print("Optimizing prompt...")
        response = await optimizer.optimize_prompt(mock_request)

        print("OPTIMIZED PROMPT:")
        print(response.optimized_prompt)
        print("\nCHANGES MADE:")
        for change in response.changes_made:
            print(f"- {change}")
        print("\nEXPECTED IMPROVEMENTS:")
        for improvement in response.expected_improvements:
            print(f"- {improvement}")

        # Test variation generation
        print("\n" + "=" * 50)
        print("GENERATING PROMPT VARIATIONS:")
        variations = await optimizer.suggest_prompt_variations(
            response.optimized_prompt, 2
        )

        for i, variation in enumerate(variations, 1):
            print(f"\nVARIATION {i}:")
            print(variation[:200] + "..." if len(variation) > 200 else variation)

    except ValueError as e:
        print(f"Setup error: {e}")
        print("Please set GOOGLE_API_KEY in your .env file")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
