# KRYPT — judging demo aligned to the team architecture

Use the 15 included fictional resumes and the sample AI/ML job description.

## 0:00–0:20 — User input

Show the job description and the 15-resume batch. Explain that requirements can be changed live.

## 0:20–0:40 — Orchestrator Agent

Open **Agent architecture**. Explain that the Orchestrator understands the task, delegates work, coordinates agents and tracks progress.

## 0:40–1:35 — Four specialist agents

- **Researcher:** extracts candidate details and preserves source evidence.
- **Analyst:** checks required/preferred skills, missing information and experience relevance.
- **Executor:** calculates the weighted ranking and creates a report for every candidate.
- **Validator:** independently checks source support, matching, missing fields, scores, ranks and report consistency.

Show that the Researcher and Analyst process independent candidates in parallel.

## 1:35–1:55 — Shared memory / task board

Expand the task board. Show agent statuses, output counts, evidence entries and execution history. Emphasize that this makes the workflow inspectable rather than a single black-box prompt.

## 1:55–2:20 — Orchestrator review and final verified result

Show the review status and final verification badge. Explain that a report inconsistency can be regenerated; real source or matching warnings stay visible and are not hidden.

## 2:20–2:45 — Candidate result

Open the ranking and a detailed candidate report. Point out matching skills, gaps, source evidence and missing information.

## 2:45–3:10 — Change requirements and re-rank

Change required skills to `Java, C++` and clear preferred skills. The same 15 resumes go through the agents again; the Java/C++ candidate should move to the top.

## 3:10–3:30 — Evaluation

Show precision, recall, NDCG, missing-field detection and report-consistency metrics. Say clearly that the displayed reference labels are synthetic demo labels, not organiser ground truth.

## Presenter reminders

- Describe the exact four-agent architecture: Researcher, Analyst, Executor, Validator.
- Do not call the four agents LLM-based autonomous agents; the current specialist logic is deterministic Python.
- Do not claim the synthetic labels are official evaluation data.
- Say that scanned PDFs require OCR before upload.
- Emphasize that KRYPT supports human review and does not make hiring decisions.

## Gemini integration (before the demo)

- Create a key in Google AI Studio and place it in the local `.env` file as `GEMINI_API_KEY=...`.
- Restart the Streamlit app and confirm the sidebar shows the Gemini model.
- Explain that Researcher and Analyst use Gemini; Executor ranking and Validator checks remain deterministic.
- Show the source-evidence audit. KRYPT accepts Gemini-extracted values and experience quotes only when supported by the original resume text.
- If the API key is unavailable or rate-limited, the deterministic fallback keeps the demo functional. Do not describe fallback output as LLM-generated.
- Use fictional sample resumes; disclose that enabled Gemini calls transmit resume text to Google's API.
