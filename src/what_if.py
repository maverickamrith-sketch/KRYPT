"""Helpers for explainable before/after job-requirement ranking comparisons."""
from __future__ import annotations


def compare_rankings(current_results: list[dict], scenario_results: list[dict]) -> list[dict]:
    """Return candidate rank movement and score delta between two screening runs."""
    current = {item["candidate_id"]: item for item in current_results}
    scenario = {item["candidate_id"]: item for item in scenario_results}
    comparison = []

    for candidate_id in current.keys() | scenario.keys():
        before = current.get(candidate_id)
        after = scenario.get(candidate_id)
        old_rank = before.get("rank") if before else None
        new_rank = after.get("rank") if after else None
        old_score = float(before.get("score", 0)) if before else 0.0
        new_score = float(after.get("score", 0)) if after else 0.0
        movement = (old_rank - new_rank) if old_rank is not None and new_rank is not None else None

        if movement is None:
            movement_label = "New / removed"
        elif movement > 0:
            movement_label = f"Moved up {movement}"
        elif movement < 0:
            movement_label = f"Moved down {abs(movement)}"
        else:
            movement_label = "No rank change"

        comparison.append({
            "candidate_id": candidate_id,
            "current_rank": old_rank,
            "scenario_rank": new_rank,
            "current_score": round(old_score, 2),
            "scenario_score": round(new_score, 2),
            "score_delta": round(new_score - old_score, 2),
            "rank_movement": movement,
            "movement_label": movement_label,
        })
    return sorted(
        comparison,
        key=lambda row: (
            row["scenario_rank"] is None,
            row["scenario_rank"] or 10**9,
            row["candidate_id"],
        ),
    )
