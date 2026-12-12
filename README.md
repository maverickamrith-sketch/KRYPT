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

- **Researcher Agent:** uses Google Gemini for contextual candidate/skill extraction, then accepts only claims supported by verbatim resume evidence; builds a per-skill Evidence Passport and keeps deterministic extraction as fallback.
- **Analyst Agent:** uses Google Gemini to assess experience relevance and proposes transferable adjacent skills. Every quote is source-checked, and transferable suggestions are explicitly not verified matches. Skill precision/recall remains deterministic.
- **Executor Agent:** ranks candidates with an explainable rubric, generates an Evidence Passport in every report and powers the What-If ranking comparison.
- **Validator Agent:** checks source support, skill matching, missing-information flags, ranks, scores and reports.
- **Shared Memory / Task Board:** stores statuses, agent outputs, evidence and execution history.
- **Orchestrator Review:** combines outputs, repairs report inconsistencies where possible, and preserves unresolved warnings.
- **Final Verified Result:** ranked candidates, reports and validation status.

Researcher and Analyst process independent resumes/candidates concurrently.

## Features

- Extracts structured information from text-based PDF, DOCX and TXT resumes.
- Detects aliases and custom job skills.
- Handles missing information and potentially unrelated experience.
- Generates an Evidence Passport linking every extracted/job skill to exact resume quotes, independently checked by the Validator.
- Provides a What-If Recruitment Simulator showing rank movement and score changes when the role requirements change.
- Uses Gemini to suggest potentially transferable adjacent skills, while keeping them separate from verified matches and excluding them from ranking scores.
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
Copy-Item .env.example .env  # Windows PowerShell; then edit .env and add your Gemini key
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

See [docs/architecture.md](docs/architecture.md), [docs/demo_script.md](docs/demo_script.md) and the [resume testing and matching-accuracy guide](docs/testing_guide.md).

## Enable Google Gemini

1. Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Copy `.env.example` to `.env` in the project root.
3. Open `.env` and set `GEMINI_API_KEY=your_actual_key`.
4. Keep `.env` local. It is ignored by Git and must never be committed or pasted into chat.
5. Restart Streamlit. The sidebar shows whether Gemini is connected.

The default model is `gemini-3.8-flash`; change `GEMINI_MODEL` in `.env` to use another model enabled for your key. The Researcher and Analyst each make one schema-constrained Gemini request per screening run. If the key is absent or an API call fails, those stages fall back to deterministic Python logic. The Executor's ranking formula and the Validator's source checks remain deterministic.

**Privacy:** When Gemini is enabled, resume text is sent to Google's Gemini API for processing. Use the fictional demo resumes for the event unless you have permission to process real resumes and have reviewed the provider's current data terms and account tier.
