# KRYPT — Multi-Agent AI Resume Screening

KRYPT screens a batch of resumes against a job description using the architecture agreed by the team: one Orchestrator Agent delegates work to four specialist agents, coordinates shared memory/task-board updates, reviews the outputs and returns a final verified result.

## Architecture

```text
USER INPUT / PROBLEM STATEMENT
             |
             v
      ORCHESTRATOR AGENT
             |
             v
 +-----------+----------+----------+-----------+
 | Researcher| Analyst  | Executor | Validator |
 +-----------+----------+----------+-----------+
             |
             v
    SHARED MEMORY / TASK BOARD
             |
             v
      ORCHESTRATOR REVIEW
             |
             v
      FINAL VERIFIED RESULT
```

- **Researcher Agent:** extracts candidate details, skills, missing fields and source evidence from resumes.
- **Analyst Agent:** matches skills to the job, finds gaps and flags potentially unrelated experience for human review.
- **Executor Agent:** ranks candidates with an explainable rubric and generates an evaluation report for every candidate.
- **Validator Agent:** checks source support, skill matching, missing-information flags, ranks, scores and reports.
- **Shared Memory / Task Board:** stores statuses, agent outputs, evidence and execution history.
- **Orchestrator Review:** combines outputs, repairs report inconsistencies where possible, and preserves unresolved warnings.
- **Final Verified Result:** ranked candidates, reports and validation status.

Researcher and Analyst process independent resumes/candidates concurrently.

## Features

- Extracts structured information from text-based PDF, DOCX and TXT resumes.
- Detects aliases and custom job skills.
- Handles missing information and irrelevant/less-relevant experience.
- Ranks candidates and generates per-candidate reports.
- Re-ranks when the job requirements change.
- Shows agent statuses, evidence and execution history.
- Evaluates skill precision/recall, extraction precision/recall, ranking NDCG, missing-field precision/recall and report consistency.
- Includes 15 fictional sample resumes, one sample job description and a synthetic demo reference.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run regression tests with:

```bash
python -m pytest -q
```

## Transparent ranking rubric

| Dimension | Weight |
|---|---:|
| Required skill coverage | 65% |
| Preferred skill coverage | 15% |
| Experience fit | 10% |
| Education fit | 10% |

Unconfigured criteria are neutral, not penalties. A missing configured field is flagged and not inferred. A score is decision support, not a probability of job success or an automated hiring decision.

## Evaluation integrity

`data/ground_truth.json` contains synthetic demo labels, not the event organisers' hidden ground truth. Replace these labels with organiser-provided reference data before claiming official accuracy.

## Responsible use and limitations

- A human reviewer must make every hiring decision.
- The system does not infer protected characteristics.
- Potentially unrelated experience is flagged for inspection, not silently discarded.
- Scanned PDFs require OCR before ingestion.
- Skill matching uses an editable alias dictionary and phrase-level negation checks; ambiguous context needs review.
- Use only resumes you are authorised to process. Do not commit real candidate data, API keys or `.env` files to this public repository.

See [docs/architecture.md](docs/architecture.md) and [docs/demo_script.md](docs/demo_script.md).
