# KRYPT resume testing and matching-accuracy guide

## What is included

KRYPT keeps the original **15 fictional demo resumes** in `data/sample_resumes.json`. The new `data/resume_test_coverage.json` file maps every resume to the conditions it is intended to exercise. Candidate IDs are stable across the resumes and synthetic labels.

## Test coverage

| Candidate | Main condition(s) to demonstrate |
|---|---|
| C001 | Strong end-to-end AI/ML match with broad preferred-skill evidence |
| C002 | Alias-heavy resume: python3, ML, sklearn, natural language processing, statistical analysis, GitHub and AWS |
| C003 | Strong required-skill coverage with a forecasting / feature-engineering project |
| C004 | Missing email and phone while core skills remain present |
| C005 | Junior profile at the experience threshold, with internship evidence |
| C006 | Data-engineering profile with an explicitly limited ML statement |
| C007 | Internship candidate below the one-year experience threshold |
| C008 | Image-classification project and a partial required-skill match |
| C009 | Postgraduate academic profile with no stated employment duration |
| C010 | Java/C++ candidate with explicit absence of ML project evidence |
| C011 | Deep-learning and NLP profile |
| C012 | Sales / marketing operations profile with explicit absence of ML engineering experience |
| C013 | ML profile with education omitted |
| C014 | Postgraduate NLP / PyTorch / cloud deployment profile |
| C015 | Limited technical evidence, education missing, and ML skills explicitly not listed |

The unit tests also cover custom skills, whole-phrase matching, alias boundaries, negated mentions, optional scoring dimensions, exact evidence quotations, LLM output verification and what-if re-ranking.

## Run the tests

From the KRYPT project folder:

```powershell
python -m pytest -q
```

To run only the expanded benchmark tests:

```powershell
python -m pytest tests/test_benchmark_suite.py -q
```

## Compare multiple job roles in the app

The four additional role definitions are in `data/benchmark_job_descriptions.json`. Enter each role's required and preferred skills in the What-If Recruitment Simulator:

| Scenario | Expected top candidate | Why |
|---|---|---|
| Java Software Engineer | C010 | Direct Java and C++ evidence |
| Business Intelligence Analyst | C012 | Excel, Power BI and Data Visualization |
| NLP Engineer | C014 | Python, NLP, PyTorch, AWS and Docker |
| Cloud Data Engineer | C006 | Python, SQL, AWS, Docker, Git and Power BI |

These are expected outcomes for the current transparent scoring rubric and synthetic resumes. They are regression checks, not claims about who should be hired.

## How matching accuracy is measured

The benchmark measures each **candidate × required-skill pair** against the synthetic labels in `data/ground_truth.json`. For the baseline job there are 15 candidates × 5 required skills = **75 labelled pairs**.

KRYPT now reports:
- **Accuracy:** (true positives + true negatives) / all labelled pairs.
- **Precision:** of skills KRYPT marked as matched, how many were labelled present.
- **Recall:** of skills labelled present, how many KRYPT matched.
- **F1:** the harmonic mean of precision and recall.
- **Confusion counts:** true positives, false positives, false negatives and true negatives.

Resume extraction precision/recall, missing-field precision/recall, ranking NDCG and report consistency remain separate metrics. This matters: high skill-match accuracy does not prove ranking quality or real-world hiring validity.

## Important accuracy limitation

The sample resumes and labels are fictional and hand-labelled. The benchmark is useful for regression testing known cases and showing that matching behaves consistently. It is **not** independent validation, an organiser-provided answer key, or proof of real-world recruitment accuracy. For a credible event accuracy claim, replace or supplement the synthetic labels with a separate, human-reviewed set of resumes and job descriptions that was not used to tune the rules. Report results separately for each job family and do not present the score as a probability of candidate success.
