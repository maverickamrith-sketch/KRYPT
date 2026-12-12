# KRYPT — Multi-Agent AI Architecture

This implementation follows the architecture agreed by the team:

```text
USER INPUT / PROBLEM STATEMENT
  job description + 15 resumes
              |
              v
       ORCHESTRATOR AGENT
 understands goal · delegates subtasks · coordinates agents · tracks progress
              |
              v
      Parallel specialist work
   +----------------+----------------+----------------+----------------+
   | Researcher     | Analyst        | Executor       | Validator      |
   | gathers facts  | analyses fit   | performs tasks | checks quality |
   +----------------+----------------+----------------+----------------+
              |
              v
      SHARED MEMORY / TASK BOARD
    task status · agent outputs · evidence · execution history
              |
              v
       ORCHESTRATOR REVIEW
 combines outputs · resolves report conflicts · requests corrections
              |
              v
        FINAL VERIFIED RESULT
  ranked candidates · reports · validation status · warnings
```

## The four agents in the resume-screening problem

| Agent | Generic role in the team diagram | KRYPT responsibility | Main output |
|---|---|---|---|
| Researcher Agent | Finds information and gathers evidence | Processes each resume, uses Google Gemini for contextual fact/skill extraction in a structured JSON response, and requires verbatim source evidence before accepting an LLM-extracted value. A deterministic extractor is the fallback. Resumes are prepared concurrently and sent in one batch request. | Structured candidate profiles + source evidence |
| Analyst Agent | Analyses data and identifies insights | Compares each profile to required/preferred job skills, calculates skill precision/recall, identifies gaps and flags potentially unrelated experience. Candidate analysis is concurrent. | Candidate-to-job analysis + relevance insights |
| Executor Agent | Uses tools and performs actual tasks | Runs the transparent ranking rubric and creates one evaluation report for every candidate. | Ranked shortlist + candidate reports |
| Validator Agent | Checks accuracy, errors and completion | Checks extracted fields against resume source text, rechecks skill matches, validates missing-information flags, score/rank order and report consistency. | Validation checks + warnings |

## Orchestrator and shared memory

The Orchestrator Agent accepts the job description and resume batch, starts the specialist stages, and coordinates their dependencies. Researcher and Analyst work independently across the candidate batch in parallel. Executor depends on their outputs; Validator depends on the completed reports.

The shared task board records:
- each agent's status, start/completion time, output count and summary;
- evidence snippets collected by Researcher and Analyst;
- a timestamped execution history;
- the final verification status.

Orchestrator Review combines the results. It can regenerate an inconsistent report from the already-computed candidate result. It does not silently alter source facts or hide a skill-matching conflict: those are preserved as warnings for human review.

## Scoring rules

Default weights: 65% required-skill coverage, 15% preferred-skill coverage, 10% experience fit, and 10% education fit. Each component is normalized to 0–1 before applying weights. An unconfigured criterion is neutral (1.0). If a configured field is absent, the candidate receives 0 for that component and the report flags the field. Scores are decision support, not hiring decisions.

## Evaluation and integrity

- Job-skill precision and required-skill recall measure matching output.
- Extraction precision/recall compares extracted skills with the synthetic hand-labelled demo reference.
- NDCG compares the predicted ordering with synthetic relevance labels.
- Missing-field precision/recall checks absence flags.
- Report consistency verifies that reports match structured profiles, scores and match outputs.
- Validator checks confirm source support, match consistency, missing information and rank/report consistency.

The 15 fictional sample resumes intentionally include missing information and experience that is less relevant to the example AI/ML role. The included reference data is synthetic, not event-organiser ground truth. Official event accuracy must be measured using the organiser-provided labels.

## Technical limits and responsible use

- The current implementation is deterministic and requires no external model key.
- Text-based PDF, DOCX and TXT files are supported. Scanned PDFs need OCR beforehand.
- Skill discovery uses an editable alias dictionary and phrase-level negation checks; ambiguous wording needs human review.
- Potentially unrelated experience is flagged, not silently discarded or used as an automatic rejection.
- Protected characteristics are not extracted or scored. A human must make every hiring decision.

## Gemini setup and privacy

Set `GEMINI_API_KEY` and optionally `GEMINI_MODEL` in a local `.env` file. `.env` is ignored by Git; never commit API keys. The default model is `gemini-3.8-flash`. Each pipeline run makes one Gemini request for Researcher extraction and one for Analyst contextual experience analysis. Gemini is not called for ranking or validation. When Gemini is enabled, resume text is sent to Google's API; use fictional resumes for the demo unless real-resume processing is authorized and the applicable data terms have been reviewed.

## Differentiating capabilities

### 1. Evidence Passport

The Researcher stores per-skill source quotes in `ResumeProfile.skill_evidence`. The Report Agent turns job requirements into a passport with one of three statuses: verified match (exact source evidence plus deterministic match), evidence found — review match, or not evidenced in resume. Extracted skills also receive source snippets. The Validator rechecks every quote against the original resume and rejects unsupported verified claims. A missing mention is labelled “not evidenced”, not proof that a person lacks the skill.

### 2. What-If Recruitment Simulator

The dashboard lets a reviewer define an alternative role and reruns the same orchestrated workflow over the same resume batch. `src/what_if.py` compares candidate ranks and scores, shows movement up/down and highlights the change in the top-ranked candidate. The score delta is computed only from the explicit deterministic rubric.

### 3. Transferable Skill Intelligence

Gemini may identify adjacent skills for a job requirement that is not directly evidenced. Each suggestion must name a skill already extracted from the candidate, include an exact quote from the resume, point to a job requirement, and state why the experience may transfer. The Validator rechecks the quote and separation conditions. Transferable suggestions are displayed as hypotheses for human review; they do not count as exact matches and never change ranking scores.

