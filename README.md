# KRYPT — Multi-Agent Resume Intelligence

KRYPT screens a batch of resumes against a job description using four specialist agents coordinated by an orchestrator.

## Features
- Ingest text-based PDF, DOCX and TXT resumes.
- Extract structured candidate details, skills, missing fields and source evidence.
- Match required and preferred skills with alias-aware and custom-skill matching.
- Rank candidates with a transparent weighted score.
- Generate a report for every candidate and re-rank when job requirements change.
- Evaluate job-skill precision/recall, extraction precision/recall, ranking NDCG, missing-field precision/recall and report consistency.
- Includes 15 fictional resumes and synthetic reference labels for a repeatable demo.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Run tests with `python -m pytest -q`.

## Pipeline

```text
Resume files + Job Description
  -> Orchestrator
  -> Extraction Agent
  -> Skill Matching Agent
  -> Ranking Agent
  -> Report Agent
  -> Streamlit dashboard / JSON reports
```

See [docs/architecture.md](docs/architecture.md) and [docs/demo_script.md](docs/demo_script.md).

## Transparent ranking rubric

| Dimension | Weight |
|---|---:|
| Required skill coverage | 65% |
| Preferred skill coverage | 15% |
| Experience fit | 10% |
| Education fit | 10% |

Unconfigured criteria are neutral, not penalties. A missing configured field is flagged and not inferred. Scores support review; they are not hiring decisions.

## Evaluation integrity

`data/ground_truth.json` contains synthetic demo labels, not the event organisers' hidden ground truth. The Evaluation tab distinguishes job-fit metrics from extraction metrics and reports the synthetic reference label. Replace these labels with organiser-provided ground truth before reporting official event accuracy.

## Responsible use and limitations

- KRYPT is decision support; a human reviewer must make every hiring decision.
- The system does not infer protected characteristics.
- Scanned PDFs require OCR before ingestion.
- Skill recognition uses an editable alias dictionary and phrase-level negation checks; it cannot understand every synonym or context.
- Use only resumes you are authorised to process. Do not commit real candidate data, API keys or `.env` files to this public repository.

## Project layout

- `app.py` — Streamlit interface
- `src/` — extraction, matching, ranking, reporting, orchestration and evaluation modules
- `data/` — fictional demo resumes, job description and synthetic labels
- `tests/` — automated regression tests
- `docs/` — architecture and demo guide
