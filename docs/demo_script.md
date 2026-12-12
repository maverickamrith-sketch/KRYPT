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

## Three novelty demonstrations

### Evidence Passport

Open a candidate report and expand the Evidence Passport. Select a verified skill to show its exact resume quote. Then choose a candidate whose resume does not mention a required skill and show “Not evidenced in resume”. Explain that this is an evidence statement, not a claim that the candidate cannot perform the skill.

### What-If Recruitment Simulator

Open the What-If tab. Keep the default AI/ML role as the baseline and run the Java Systems Engineer scenario with Java and C++ required. Show the same 15 resumes being re-ranked, the previous/new rank columns, score deltas and the top-candidate change.

### Transferable Skill Intelligence

With a valid Gemini key configured, open a candidate whose resume has relevant adjacent skills but does not directly evidence a required skill. Show the related-skill suggestion and its source quote. Emphasize that it is only a possible transfer, is independently checked against the resume, is not marked as a verified skill, and does not increase the score. Without Gemini or when no defensible suggestion exists, the feature correctly shows no suggestion.
