# KRYPT architecture

## Multi-agent workflow

```text
PDF / DOCX / TXT resumes + job description
                  |
                  v
             Orchestrator
                  |
                  v
          1. Extraction Agent
       text -> typed ResumeProfile
       fields + missing flags + evidence
                  |
                  v
       2. Skill Matching Agent
   aliases/custom skills -> matches/gaps
       job precision + required recall
                  |
                  v
           3. Ranking Agent
      weighted score + score components
                  |
                  v
            4. Report Agent
  candidate report + evidence + human review
                  |
                  v
         Streamlit dashboard / JSON
```

## Agent contracts

| Agent | Input | Output | Responsibility |
|---|---|---|---|
| Extraction | Resume document (`filename`, `raw_text`, optional ID) | `ResumeProfile` | Extract structured facts, skills, evidence snippets and missing fields |
| Skill Matching | `ResumeProfile` + `JobDescription` | Match dictionary | Canonicalize aliases, match required/preferred skills, identify gaps, compute precision/recall |
| Ranking | Profiles + match outputs + job | Ordered candidate records | Apply configured weighted rubric and produce a score breakdown |
| Report | Ranked candidate + rank + job title | JSON-compatible report | Summarize only extracted facts, matching results and evidence; require human review |
| Orchestrator | Resume batch + job | Ranked reports | Run agents in dependency order; re-run matching/ranking/reporting when requirements change |

## Scoring rules

Default weights are 65% required skills, 15% preferred skills, 10% experience and 10% education. Each component is normalized to 0–1 before applying weights. An unconfigured criterion is neutral (1.0). If a configured field is absent, the candidate receives 0 for that component and the report flags the field. The final score is a ranking aid, not a probability of success.

## Evaluation

- Job-skill precision: matched required/preferred skills divided by extracted candidate skills.
- Required-skill recall: matched required skills divided by required skills in the job description.
- Extraction precision/recall: profile skills compared with synthetic hand-labelled skills per demo candidate.
- NDCG: predicted order compared with the synthetic relevance labels.
- Missing-field precision/recall: detected absent fields compared with synthetic missing-field labels.
- Report consistency: checks that report fields agree with the profile and match output.

The synthetic benchmark allows repeatable local regression checks. It is not organiser ground truth. Official event scores require the organisers' own labels.

## Design decisions and limits

- The MVP is deterministic and has no external LLM/API dependency, so it is reproducible during judging.
- The agents are separate modules with explicit input/output contracts coordinated by the orchestrator.
- Skill extraction uses an editable alias list and phrase-level negation checks. It cannot fully understand resume context or every synonym.
- PDF text extraction does not perform OCR. Scanned PDFs must be OCR-processed before upload.
- Protected characteristics are not extracted or scored. Human review remains mandatory.
