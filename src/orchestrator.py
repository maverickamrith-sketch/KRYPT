"""Top-level Orchestrator Agent for the four-agent KRYPT architecture."""
from __future__ import annotations

from .agents import AnalystAgent, ExecutorAgent, ResearcherAgent, ValidatorAgent
from .models import JobDescription
from .task_board import SharedTaskBoard
from .gemini_client import GeminiService


class ResumeScreeningOrchestrator:
    """Coordinate specialists, share evidence, review outputs and emit a verified result."""

    name = "Orchestrator Agent"

    def __init__(self, gemini_service: GeminiService | None = None) -> None:
        self.gemini_service = gemini_service or GeminiService()
        self.researcher = ResearcherAgent(self.gemini_service)
        self.analyst = AnalystAgent(self.gemini_service)
        self.executor = ExecutorAgent()
        self.validator = ValidatorAgent()
        self.task_board = SharedTaskBoard()
        self.last_run: dict = {}

    def run(self, resume_docs: list[dict], job: JobDescription) -> list[dict]:
        self.task_board = SharedTaskBoard()
        board = self.task_board
        board.start(self.name, "Understood the job description and delegated the resume batch across specialist agents.")

        try:
            gemini_mode = "Gemini enabled" if self.gemini_service.enabled else "deterministic fallback (Gemini API key not configured)"
            board.start("Researcher Agent", f"Researching {len(resume_docs)} resume(s); {gemini_mode}.")
            profiles = self.researcher.run(resume_docs, board)
            board.complete("Researcher Agent", "Structured candidate profiles and source evidence collected.", len(profiles))

            board.start("Analyst Agent", "Analysing skill fit, missing information and potentially unrelated experience in parallel.")
            analysis = self.analyst.run(profiles, job, board)
            board.complete("Analyst Agent", "Candidate-to-role analysis and evidence-backed gaps prepared.", len(analysis))

            board.start("Executor Agent", "Executing the ranking rubric and generating a report for every candidate.")
            ranked = self.executor.run(profiles, analysis, job)
            board.complete("Executor Agent", "Ranked shortlist and individual reports generated.", len(ranked))

            board.start("Validator Agent", "Checking source support, skill matching, missing fields, scores, ranks and reports.")
            validation = self.validator.validate(ranked, job)
            board.complete(
                "Validator Agent",
                f"Validation completed: {validation['verified_candidates']}/{len(ranked)} reports internally consistent; {len(validation['issues'])} issue(s).",
                len(ranked),
            )

            board.start("Orchestrator Review", "Combining agent outputs, resolving report inconsistencies and deciding final verification status.")
            # The review stage can safely repair presentation/report ordering inconsistencies.
            # Source-data or matching conflicts remain visible as warnings; they are never hidden.
            report_issues = [issue for issue in validation["issues"] if issue.get("type") == "report_consistency"]
            if report_issues:
                board.add_evidence("SYSTEM", "review_correction", f"Regenerated {len(report_issues)} inconsistent candidate report(s).")
                ranked = self.executor.refresh_reports(ranked, job)
                validation = self.validator.validate(ranked, job)

            unresolved = validation["issues"]
            for item in ranked:
                candidate_issues = [issue for issue in unresolved if issue["candidate_id"] == item["candidate_id"]]
                item["validation"] = {
                    "status": "verified" if not candidate_issues else "needs_human_review",
                    "issues": candidate_issues,
                }
                item["final_status"] = item["validation"]["status"]

            final_status = "verified" if not unresolved else "verified_with_warnings"
            review_summary = (
                "All validator checks passed. Final candidate reports are internally consistent."
                if not unresolved else
                f"Final result prepared with {len(unresolved)} validation warning(s) flagged for human review."
            )
            board.complete("Orchestrator Review", review_summary, len(ranked))
            board.complete(self.name, "All specialist outputs consolidated and final status assigned.", len(ranked))
            board.set_final_result(final_status, review_summary)

            self.last_run = {
                "status": final_status,
                "validation": validation,
                "task_board": board.snapshot(),
                "job_title": job.title,
                "candidate_count": len(ranked),
                "llm": self.gemini_service.status(),
            }
            return ranked
        except Exception as exc:
            board.fail(self.name, str(exc))
            board.set_final_result("failed", f"Pipeline stopped: {exc}")
            self.last_run = {
                "status": "failed",
                "task_board": board.snapshot(),
                "error": str(exc),
                "llm": self.gemini_service.status(),
            }
            raise


def run_pipeline(resume_docs: list[dict], job: JobDescription) -> list[dict]:
    """Backwards-compatible convenience entry point used by the UI and tests."""
    return ResumeScreeningOrchestrator().run(resume_docs, job)
