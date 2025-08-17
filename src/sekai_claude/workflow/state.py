"""
State management for the LangGraph optimization workflow.
"""

from typing import List, Dict, Any, Optional, TypedDict
from pydantic import BaseModel
import json
from datetime import datetime


class OptimizationState(TypedDict):
    """State schema for the recommendation optimization workflow."""

    # Iteration tracking
    iteration: int
    max_iterations: int

    # Current prompt and history
    current_prompt: str
    prompt_history: List[Dict[str, Any]]

    # User and data context
    user_id: int
    user_profile: Dict[str, Any]
    candidates: List[Dict[str, Any]]

    # Latest results
    last_recommendations: List[int]
    last_eval_metrics: Dict[str, float]
    last_eval_score: float

    # Historical tracking
    eval_history: List[Dict[str, Any]]
    score_history: List[float]

    # Convergence and control
    convergence_status: str  # "improving", "plateaued", "complete", "failed"
    target_score: float
    plateau_threshold: int
    improvement_threshold: float

    # Error tracking
    errors: List[str]

    # Timing and performance
    start_time: str
    iteration_times: List[float]


class IterationResult(BaseModel):
    """Results from a single optimization iteration."""

    iteration: int
    prompt_used: str
    recommendations: List[int]
    eval_metrics: Dict[str, float]
    eval_score: float
    evaluation_feedback: str
    prompt_changes: Optional[List[str]] = None
    iteration_time: float
    timestamp: str


class OptimizationSummary(BaseModel):
    """Summary of the entire optimization process."""

    user_id: int
    total_iterations: int
    final_score: float
    best_score: float
    best_iteration: int
    final_prompt: str
    convergence_reason: str
    total_time: float
    improvement_trend: List[float]
    successful: bool


def create_initial_state(
    user_id: int,
    user_profile: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    initial_prompt: str,
    target_score: float = 0.75,
    max_iterations: int = 10,
    plateau_threshold: int = 3,
    improvement_threshold: float = 0.01,
) -> OptimizationState:
    """Create the initial state for optimization workflow."""

    return OptimizationState(
        # Iteration tracking
        iteration=0,
        max_iterations=max_iterations,
        # Prompt management
        current_prompt=initial_prompt,
        prompt_history=[],
        # User context
        user_id=user_id,
        user_profile=user_profile,
        candidates=candidates,
        # Results tracking
        last_recommendations=[],
        last_eval_metrics={},
        last_eval_score=0.0,
        # History
        eval_history=[],
        score_history=[],
        # Convergence control
        convergence_status="improving",
        target_score=target_score,
        plateau_threshold=plateau_threshold,
        improvement_threshold=improvement_threshold,
        # Error tracking
        errors=[],
        # Timing
        start_time=datetime.now().isoformat(),
        iteration_times=[],
    )


def update_state_after_recommendation(
    state: OptimizationState, recommendations: List[int], iteration_time: float
) -> OptimizationState:
    """Update state after recommendation generation."""

    state = state.copy()
    state["last_recommendations"] = recommendations
    state["iteration_times"].append(iteration_time)

    return state


def update_state_after_evaluation(
    state: OptimizationState,
    eval_metrics: Dict[str, float],
    eval_score: float,
    evaluation_feedback: str,
    all_stories: Optional[List[Dict[str, Any]]] = None,
) -> OptimizationState:
    """Update state after evaluation."""

    state = state.copy()

    # Update current evaluation results
    state["last_eval_metrics"] = eval_metrics
    state["last_eval_score"] = eval_score

    # Increment iteration counter after completing evaluation
    # This represents completing one full iteration (recommend -> evaluate)
    state["iteration"] += 1

    # Add to history (use the updated iteration number)
    iteration_result = {
        "iteration": state["iteration"],
        "prompt": state["current_prompt"],
        "recommendations": state["last_recommendations"],
        "eval_metrics": eval_metrics,
        "eval_score": eval_score,
        "evaluation_feedback": evaluation_feedback,
        "timestamp": datetime.now().isoformat(),
    }

    # Add all_stories information if available
    if all_stories:
        story_ids = [
            story.get("metadata", {}).get("content_id", "unknown")
            for story in all_stories
        ]
        story_titles = [
            story.get("metadata", {}).get("title", "Unknown") for story in all_stories
        ]
        iteration_result["all_stories_count"] = len(all_stories)
        iteration_result["all_stories_ids"] = story_ids
        iteration_result["all_stories_titles"] = story_titles[
            :10
        ]  # Limit to first 10 titles to avoid too much data

    state["eval_history"].append(iteration_result)
    state["score_history"].append(eval_score)

    return state


def update_state_after_optimization(
    state: OptimizationState, new_prompt: str, prompt_changes: List[str]
) -> OptimizationState:
    """Update state after prompt optimization."""

    state = state.copy()

    # Save current prompt to history
    prompt_entry = {
        "iteration": state[
            "iteration"
        ],  # Current iteration number (already incremented in evaluation)
        "prompt": state["current_prompt"],
        "score": state["last_eval_score"],
        "changes": prompt_changes,
        "timestamp": datetime.now().isoformat(),
    }
    state["prompt_history"].append(prompt_entry)

    # Update to new prompt
    state["current_prompt"] = new_prompt
    # Note: iteration counter is now incremented in update_state_after_evaluation

    return state


def check_convergence(state: OptimizationState) -> OptimizationState:
    """Check convergence status and update state accordingly."""

    state = state.copy()

    current_score = state["last_eval_score"]
    target_score = state["target_score"]
    max_iterations = state["max_iterations"]
    plateau_threshold = state["plateau_threshold"]
    improvement_threshold = state["improvement_threshold"]
    score_history = state["score_history"]

    # Check if target score achieved
    if current_score >= target_score:
        state["convergence_status"] = "complete"
        return state

    # Check if max iterations reached
    if state["iteration"] >= max_iterations:
        state["convergence_status"] = "failed"
        return state

    # Check for plateau (no improvement in recent iterations)
    if len(score_history) >= plateau_threshold:
        recent_scores = score_history[-plateau_threshold:]
        max_recent = max(recent_scores)
        min_recent = min(recent_scores)

        # If improvement in recent iterations is below threshold
        if max_recent - min_recent < improvement_threshold:
            state["convergence_status"] = "plateaued"
            return state

    # Check for improvement trend
    if len(score_history) >= 2:
        recent_improvement = score_history[-1] - score_history[-2]

        if recent_improvement > improvement_threshold:
            state["convergence_status"] = "improving"
        elif recent_improvement < -improvement_threshold:
            state["convergence_status"] = "declining"
        else:
            state["convergence_status"] = "stable"
    else:
        state["convergence_status"] = "improving"

    return state


def add_error_to_state(
    state: OptimizationState, error_message: str
) -> OptimizationState:
    """Add an error to the state."""

    state = state.copy()
    error_entry = {
        "iteration": state["iteration"],
        "error": error_message,
        "timestamp": datetime.now().isoformat(),
    }
    state["errors"].append(error_entry)

    return state


def get_optimization_summary(state: OptimizationState) -> OptimizationSummary:
    """Generate a summary of the optimization process."""

    score_history = state["score_history"]

    # Find best iteration
    best_score = max(score_history) if score_history else 0.0
    best_iteration = score_history.index(best_score) + 1 if score_history else 0

    # Calculate total time
    start_time = datetime.fromisoformat(state["start_time"])
    total_time = (datetime.now() - start_time).total_seconds()

    # Determine success
    successful = (
        state["convergence_status"] == "complete"
        or state["last_eval_score"] >= state["target_score"]
    )

    # Get convergence reason
    convergence_reasons = {
        "complete": f"Target score {state['target_score']:.3f} achieved",
        "failed": f"Max iterations ({state['max_iterations']}) reached",
        "plateaued": f"No improvement for {state['plateau_threshold']} iterations",
        "improving": "Process still improving",
        "declining": "Scores declining",
        "stable": "Scores stable",
    }

    convergence_reason = convergence_reasons.get(
        state["convergence_status"], "Unknown convergence status"
    )

    return OptimizationSummary(
        user_id=state["user_id"],
        total_iterations=state["iteration"],
        final_score=state["last_eval_score"],
        best_score=best_score,
        best_iteration=best_iteration,
        final_prompt=state["current_prompt"],
        convergence_reason=convergence_reason,
        total_time=total_time,
        improvement_trend=score_history,
        successful=successful,
    )


def save_state_to_file(state: OptimizationState, filepath: str) -> None:
    """Save state to a JSON file."""

    # Convert state to serializable format
    serializable_state = dict(state)

    with open(filepath, "w") as f:
        json.dump(serializable_state, f, indent=2, default=str)


def load_state_from_file(filepath: str) -> OptimizationState:
    """Load state from a JSON file."""

    with open(filepath, "r") as f:
        data = json.load(f)

    return OptimizationState(**data)


def print_state_summary(state: OptimizationState) -> None:
    """Print a human-readable summary of the current state."""

    print(f"\n=== Optimization State Summary ===")
    print(f"User ID: {state['user_id']}")
    print(f"Iteration: {state['iteration']}/{state['max_iterations']}")
    print(
        f"Current Score: {state['last_eval_score']:.3f} (Target: {state['target_score']:.3f})"
    )
    print(f"Status: {state['convergence_status']}")

    if state["score_history"]:
        best_score = max(state["score_history"])
        print(f"Best Score: {best_score:.3f}")

        if len(state["score_history"]) >= 2:
            improvement = state["score_history"][-1] - state["score_history"][-2]
            print(f"Last Improvement: {improvement:+.3f}")

    if state["errors"]:
        print(f"Errors: {len(state['errors'])}")

    print("=" * 35)


def main():
    """Example usage of state management."""

    # Create example state
    user_profile = {
        "user_id": 606827,
        "interest_tags": ["naruto", "romance", "anime"],
        "interaction_history": [233822, 238383],
    }

    candidates = [
        {"content_id": 123, "similarity": 0.8, "metadata": {"title": "Test Story"}}
    ]

    initial_prompt = "Select 10 stories for this user: {user_tags}"

    # Create initial state
    state = create_initial_state(
        user_id=606827,
        user_profile=user_profile,
        candidates=candidates,
        initial_prompt=initial_prompt,
    )

    print("Initial state created")
    print_state_summary(state)

    # Simulate some iterations
    for i in range(3):
        # Simulate recommendation
        state = update_state_after_recommendation(
            state, [123, 124, 125, 126, 127, 128, 129, 130, 131, 132], 1.5
        )

        # Simulate evaluation
        eval_metrics = {
            "semantic_similarity": 0.5 + i * 0.1,
            "tag_coverage": 0.4 + i * 0.1,
            "diversity_score": 0.6,
            "engagement_prediction": 0.5,
            "composite_score": 0.5 + i * 0.1,
        }

        state = update_state_after_evaluation(
            state, eval_metrics, eval_metrics["composite_score"], "Good improvement"
        )

        # Check convergence
        state = check_convergence(state)

        print(f"\nAfter iteration {i+1}:")
        print_state_summary(state)

        if state["convergence_status"] in ["complete", "failed", "plateaued"]:
            break

        # Simulate optimization
        new_prompt = f"{initial_prompt} - Improved version {i+1}"
        state = update_state_after_optimization(
            state, new_prompt, ["Added specificity"]
        )

    # Generate summary
    summary = get_optimization_summary(state)
    print(f"\nFinal Summary:")
    print(f"Total iterations: {summary.total_iterations}")
    print(f"Best score: {summary.best_score:.3f}")
    print(f"Successful: {summary.successful}")
    print(f"Convergence reason: {summary.convergence_reason}")


if __name__ == "__main__":
    main()
