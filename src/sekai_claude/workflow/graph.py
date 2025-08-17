"""
LangGraph workflow implementation for the recommendation optimization system.
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import time
from typing import Dict, Any
import traceback

from sekai_claude.workflow.state import (
    OptimizationState,
    create_initial_state,
    update_state_after_recommendation,
    update_state_after_evaluation,
    update_state_after_optimization,
    check_convergence,
    add_error_to_state,
    get_optimization_summary,
    print_state_summary,
)
from sekai_claude.agents.recommendation_agent import (
    RecommendationAgent,
    RecommendationRequest,
)
from sekai_claude.agents.evaluation_agent import EvaluationAgent, EvaluationRequest
from sekai_claude.agents.prompt_optimizer import PromptOptimizer, OptimizationRequest
from sekai_claude.indexing.chromadb_manager import ChromaDBManager
from sekai_claude.utils.data_loader import DataLoader


class RecommendationOptimizationWorkflow:
    """LangGraph workflow for iterative recommendation optimization."""

    def __init__(
        self,
        chroma_manager: ChromaDBManager,
        data_loader: DataLoader,
        initial_prompt: str = None,
    ):

        self.chroma_manager = chroma_manager
        self.data_loader = data_loader

        # Initialize agents
        self.recommendation_agent = RecommendationAgent()
        self.evaluation_agent = EvaluationAgent()
        self.prompt_optimizer = PromptOptimizer()

        # Default initial prompt
        self.initial_prompt = initial_prompt or self._get_default_initial_prompt()

        # Create the workflow graph
        self.workflow = self._create_workflow()

        # Compile with memory for checkpointing
        memory = MemorySaver()
        self.app = self.workflow.compile(checkpointer=memory)

    def _get_default_initial_prompt(self) -> str:
        """Get the default initial prompt template."""
        return """
User Profile:
- Primary interests: {user_tags}
- Recent interactions: {interaction_history}

Candidate Stories (Top 50 by similarity):
{candidates}

Task: Select exactly 10 stories that best match this user's interests. Consider:
1. Strong alignment with user's stated interests
2. Story quality and engagement metrics
3. Some variety in themes and characters
4. Balance of familiar and exploratory content

Return a JSON object with 'content_ids' field containing exactly 10 content IDs as integers.
Example: {{"content_ids": [123, 456, 789, ...]}}
"""

    def _create_workflow(self) -> StateGraph:
        """Create the LangGraph workflow."""

        # Create workflow graph
        workflow = StateGraph(OptimizationState)

        # Add nodes
        workflow.add_node("initialize", self._initialize_node)
        workflow.add_node("recommend", self._recommendation_node)
        workflow.add_node("evaluate", self._evaluation_node)
        workflow.add_node("check_convergence", self._convergence_node)
        workflow.add_node("optimize_prompt", self._optimization_node)

        # Add edges
        workflow.add_edge("initialize", "recommend")
        workflow.add_edge("recommend", "evaluate")
        workflow.add_edge("evaluate", "check_convergence")

        # Conditional edges from convergence check
        workflow.add_conditional_edges(
            "check_convergence",
            self._should_continue,
            {"continue": "optimize_prompt", "complete": END},
        )

        workflow.add_edge("optimize_prompt", "recommend")

        # Set entry point
        workflow.set_entry_point("initialize")

        return workflow

    def _initialize_node(self, state: OptimizationState) -> OptimizationState:
        """Initialize the optimization process."""

        print(f"\n[OPTIMIZATION] Starting optimization for user {state['user_id']}")
        print(f"Target score: {state['target_score']:.3f}")
        print(f"Max iterations: {state['max_iterations']}")

        # The state should already be properly initialized
        # Just log the initialization
        print(f"Initial prompt length: {len(state['current_prompt'])} characters")
        print(f"Candidates available: {len(state['candidates'])}")

        return state

    async def _recommendation_node(self, state: OptimizationState) -> OptimizationState:
        """Generate recommendations using the current prompt."""

        print(
            f"\n[ITERATION] Iteration {state['iteration'] + 1}: Generating recommendations..."
        )

        try:
            start_time = time.time()

            # Prepare recommendation request
            request = RecommendationRequest(
                user_id=state["user_id"],
                user_tags=state["user_profile"]["interest_tags"],
                interaction_history=state["user_profile"].get(
                    "interaction_history", []
                ),
                candidates=state["candidates"],
                prompt_template=state["current_prompt"],
            )

            # Generate recommendations
            response = await self.recommendation_agent.generate_recommendations(request)
            iteration_time = time.time() - start_time

            # Update state
            state = update_state_after_recommendation(
                state, response.content_ids, iteration_time
            )

            print(
                f"[SUCCESS] Generated {len(response.content_ids)} recommendations in {iteration_time:.2f}s"
            )

        except Exception as e:
            error_msg = f"Recommendation generation failed: {str(e)}"
            print(f"[ERROR] {error_msg}")

            state = add_error_to_state(state, error_msg)

            # Fallback: use top candidates by similarity
            fallback_recs = [
                int(c["metadata"]["content_id"]) for c in state["candidates"][:10]
            ]
            state = update_state_after_recommendation(state, fallback_recs, 0.0)

        return state

    async def _evaluation_node(self, state: OptimizationState) -> OptimizationState:
        """Evaluate the generated recommendations."""

        print("[EVALUATION] Evaluating recommendations...")

        try:
            # Get all stories for evaluation context
            all_stories = self._get_all_stories_for_evaluation(state)

            # Prepare evaluation request
            request = EvaluationRequest(
                user_id=state["user_id"],
                user_profile=state["user_profile"],
                all_stories=all_stories,
                recommendations=state["last_recommendations"],
            )

            # Perform evaluation
            evaluation = await self.evaluation_agent.evaluate_recommendations(request)

            # Update state
            state = update_state_after_evaluation(
                state,
                {
                    "semantic_similarity": evaluation.semantic_similarity,
                    "tag_coverage": evaluation.tag_coverage,
                    "diversity_score": evaluation.diversity_score,
                    "engagement_prediction": evaluation.engagement_prediction,
                },
                evaluation.composite_score,
                evaluation.detailed_feedback,
                all_stories,  # Pass all_stories for logging
            )

            print("[EVALUATION] Evaluation complete:")
            print(f"   Composite Score: {evaluation.composite_score:.3f}")
            print(f"   Tag Coverage: {evaluation.tag_coverage:.3f}")
            print(f"   Diversity: {evaluation.diversity_score:.3f}")
            print(f"   Semantic Similarity: {evaluation.semantic_similarity:.3f}")
            print(f"   Stories used for evaluation: {len(all_stories)}")

            # Log the all_stories content IDs for debugging
            if all_stories:
                story_ids = [
                    story.get("metadata", {}).get("content_id", "unknown")
                    for story in all_stories
                ]
                print(
                    f"   All stories IDs: {story_ids[:10]}{'...' if len(story_ids) > 10 else ''}"
                )  # Show first 10 IDs

        except Exception as e:
            error_msg = f"Evaluation failed: {str(e)}"
            print(f"[ERROR] {error_msg}")

            state = add_error_to_state(state, error_msg)

            # Fallback evaluation with basic metrics
            fallback_metrics = {
                "semantic_similarity": 0.3,
                "tag_coverage": 0.4,
                "diversity_score": 0.5,
                "engagement_prediction": 0.4,
            }
            fallback_score = 0.4

            state = update_state_after_evaluation(
                state,
                fallback_metrics,
                fallback_score,
                "Fallback evaluation due to error",
            )

        return state

    def _convergence_node(self, state: OptimizationState) -> OptimizationState:
        """Check convergence status."""

        print("[CONVERGENCE] Checking convergence...")

        # Update convergence status
        state = check_convergence(state)

        status = state["convergence_status"]
        current_score = state["last_eval_score"]
        target_score = state["target_score"]

        print(f"   Status: {status}")
        print(f"   Current Score: {current_score:.3f} / Target: {target_score:.3f}")

        if status == "complete":
            print(
                f"[SUCCESS] TARGET ACHIEVED! Score {current_score:.3f} >= {target_score:.3f}"
            )
        elif status == "failed":
            print("[WARNING] Max iterations reached without achieving target")
        elif status == "plateaued":
            print("[INFO] Performance plateaued - stopping optimization")

        return state

    async def _optimization_node(self, state: OptimizationState) -> OptimizationState:
        """Optimize the prompt based on evaluation feedback."""

        print("[OPTIMIZATION] Optimizing prompt...")

        try:
            # Prepare optimization request
            request = OptimizationRequest(
                current_prompt=state["current_prompt"],
                evaluation_history=state["eval_history"],
                failure_patterns=self._extract_failure_patterns(state),
                target_metrics={
                    "semantic_similarity": 0.7,
                    "tag_coverage": 0.8,
                    "diversity_score": 0.6,
                    "engagement_prediction": 0.6,
                    "composite_score": state["target_score"],
                },
            )

            # Optimize prompt
            optimization = await self.prompt_optimizer.optimize_prompt(request)

            # Update state
            state = update_state_after_optimization(
                state, optimization.optimized_prompt, optimization.changes_made
            )

            print("[SUCCESS] Prompt optimized:")
            for change in optimization.changes_made:
                print(f"   - {change}")

        except Exception as e:
            error_msg = f"Prompt optimization failed: {str(e)}"
            print(f"[ERROR] {error_msg}")

            state = add_error_to_state(state, error_msg)

            # Simple fallback optimization
            enhanced_prompt = (
                state["current_prompt"]
                + "\n\nFocus on better tag matching and diversity."
            )
            state = update_state_after_optimization(
                state, enhanced_prompt, ["Added basic enhancement"]
            )

        return state

    def _should_continue(self, state: OptimizationState) -> str:
        """Determine if optimization should continue."""

        status = state["convergence_status"]

        if status in ["complete", "failed", "plateaued"]:
            return "complete"
        else:
            return "continue"

    def _extract_failure_patterns(self, state: OptimizationState) -> list:
        """Extract failure patterns from evaluation history."""

        patterns = []

        # Check recent evaluation feedback
        if state["eval_history"]:
            recent_eval = state["eval_history"][-1]

            # Analyze metrics
            if recent_eval["eval_metrics"].get("tag_coverage", 0) < 0.5:
                patterns.append("Low tag coverage - missing user interests")

            if recent_eval["eval_metrics"].get("diversity_score", 0) < 0.4:
                patterns.append("Low diversity - recommendations too similar")

            if recent_eval["eval_metrics"].get("semantic_similarity", 0) < 0.5:
                patterns.append("Poor semantic alignment with ideal recommendations")

        # Check for declining scores
        if len(state["score_history"]) >= 2:
            if state["score_history"][-1] < state["score_history"][-2]:
                patterns.append("Score declining from previous iteration")

        return patterns

    def _get_all_stories_for_evaluation(self, state: OptimizationState) -> list:
        """Get all stories formatted for evaluation using the same candidate logic."""

        try:
            # For evaluation, we use a larger candidate set to provide context
            # This mirrors the logic from main.py get_candidates_for_user()

            # We need user embeddings - check if they're available in candidates
            # If candidates are already in state, we can expand from there
            if "candidates" in state and state["candidates"]:
                # Use existing candidates as the story set for evaluation
                print(
                    f"[EVALUATION] Using {len(state['candidates'])} candidate stories for evaluation"
                )
                return state["candidates"]
            else:
                # Fallback: try to get candidates directly (though we'd need user embeddings)
                print(
                    "[WARNING] No candidates in state, using empty story set for evaluation"
                )
                return []

        except Exception as e:
            print(f"[ERROR] Error getting stories for evaluation: {e}")
            return []

    def _format_candidates_for_evaluation(self) -> list:
        """Format candidates for evaluation context."""

        # This should ideally come from the state or be passed in
        # For now, return an empty list as fallback
        return []

    async def run_optimization(
        self,
        user_id: int,
        user_profile: Dict[str, Any],
        candidates: list,
        config: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """Run the complete optimization workflow."""

        # Create initial state
        initial_state = create_initial_state(
            user_id=user_id,
            user_profile=user_profile,
            candidates=candidates,
            initial_prompt=self.initial_prompt,
            target_score=config.get("target_score", 0.75) if config else 0.75,
            max_iterations=config.get("max_iterations", 10) if config else 10,
        )

        # Configure workflow execution
        workflow_config = {"configurable": {"thread_id": f"user_{user_id}"}}

        try:
            # Run the workflow
            result = None
            async for step in self.app.astream(initial_state, config=workflow_config):
                # Each step returns the updated state
                for node_name, node_state in step.items():
                    result = node_state
                    print_state_summary(result)

            # Generate final summary
            summary = get_optimization_summary(result)

            return {
                "success": True,
                "final_state": result,
                "summary": summary,
                "recommendations": result["last_recommendations"],
                "final_score": result["last_eval_score"],
            }

        except Exception as e:
            error_msg = f"Workflow execution failed: {str(e)}"
            print(f"[ERROR] {error_msg}")
            print(traceback.format_exc())

            return {"success": False, "error": error_msg, "final_state": initial_state}


def main():
    """Example usage of the optimization workflow."""

    print("[TEST] Testing Optimization Workflow")

    # This would normally be initialized with real data
    # For testing, we'll create mock objects

    class MockChromeManager:
        def get_collection_stats(self):
            return {"total_content": 100}

    class MockDataLoader:
        pass

    # Create workflow with mocks
    workflow = RecommendationOptimizationWorkflow(
        chroma_manager=MockChromeManager(), data_loader=MockDataLoader()
    )

    # Test data
    user_profile = {
        "user_id": 606827,
        "interest_tags": ["naruto", "romance", "anime", "action"],
        "interaction_history": [233822, 238383, 240225],
    }

    candidates = [
        {
            "content_id": 123,
            "similarity": 0.8,
            "metadata": {
                "content_id": 123,
                "title": "Naruto Romance Story",
                "character_tags": "naruto,romance",
                "narrative_tags": "action,adventure",
                "engagement_score": 0.7,
            },
        }
    ] * 20  # Create 20 mock candidates

    # Run optimization
    result = workflow.run_optimization(
        user_id=606827,
        user_profile=user_profile,
        candidates=candidates,
        config={"target_score": 0.6, "max_iterations": 3},  # Lower targets for testing
    )

    print(f"\n{'='*50}")
    print("WORKFLOW COMPLETE")
    print(f"Success: {result['success']}")

    if result["success"]:
        summary = result["summary"]
        print(f"Final Score: {summary.final_score:.3f}")
        print(f"Total Iterations: {summary.total_iterations}")
        print(f"Convergence: {summary.convergence_reason}")
        print(f"Recommendations: {result['recommendations']}")
    else:
        print(f"Error: {result['error']}")


if __name__ == "__main__":
    main()
