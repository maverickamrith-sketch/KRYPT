"""Agent 1 — Researcher: inspect resumes and collect verifiable candidate evidence."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from ..extraction_agent import extract_profile
from ..models import ResumeProfile
from ..task_board import SharedTaskBoard


class ResearcherAgent:
    name = "Researcher Agent"

    def run(self, resume_docs: list[dict], task_board: SharedTaskBoard | None = None) -> list[ResumeProfile]:
        def inspect(index_and_doc: tuple[int, dict]) -> ResumeProfile:
            index, doc = index_and_doc
            profile = extract_profile(
                text=doc["raw_text"],
                filename=doc.get("filename", f"resume_{index}.txt"),
                candidate_id=doc.get("candidate_id") or f"CAND-{index:03d}",
            )
            if task_board:
                for field_name, snippets in profile.evidence.items():
                    for snippet in snippets:
                        task_board.add_evidence(profile.candidate_id, field_name, snippet)
            return profile

        # Each resume can be researched independently, so process the batch concurrently.
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(resume_docs)))) as pool:
            return list(pool.map(inspect, enumerate(resume_docs, start=1)))
