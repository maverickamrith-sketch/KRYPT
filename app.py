from __future__ import annotations

import json
from statistics import mean
from pathlib import Path

import pandas as pd
import streamlit as st

from src.evaluation import evaluate_results
from src.extraction_agent import extract_text_from_bytes
from src.models import JobDescription
from src.orchestrator import run_pipeline

ROOT = Path(__file__).parent
DATA = ROOT / "data"

st.set_page_config(page_title="KRYPT | Resume Intelligence", page_icon="🧭", layout="wide")
st.markdown(
    "<style>.block-container{padding-top:2rem;padding-bottom:2rem;}"
    "div[data-testid='stMetric']{background:rgba(120,120,120,.08);padding:14px;border-radius:12px;}"
    "</style>",
    unsafe_allow_html=True,
)

with (DATA / "sample_job_description.json").open(encoding="utf-8") as handle:
    sample_job = json.load(handle)
with (DATA / "sample_resumes.json").open(encoding="utf-8") as handle:
    sample_resumes = json.load(handle)

st.title("🧭 KRYPT")
st.caption("Multi-agent resume intelligence · Extract → Match → Rank → Explain")
st.write("Screen a batch of resumes against a role, inspect why each candidate ranked where they did, and re-rank instantly when requirements change.")

with st.sidebar:
    st.header("Screening setup")
    use_samples = st.toggle("Use sample dataset", value=True, help="Loads 15 fictional resumes for a repeatable demo.")
    uploaded_files = []
    if not use_samples:
        uploaded_files = st.file_uploader(
            "Upload resumes",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            help="Text-based PDFs, DOCX and TXT are supported. Scanned PDFs need OCR first.",
        ) or []
    st.divider()
    title = st.text_input("Job title", value=sample_job["title"])
    required_text = st.text_area("Required skills (comma-separated)", value=", ".join(sample_job["required_skills"]), height=90)
    preferred_text = st.text_area("Preferred skills (comma-separated)", value=", ".join(sample_job["preferred_skills"]), height=90)
    min_experience = st.number_input(
        "Minimum experience (years)", min_value=0.0, max_value=50.0,
        value=float(sample_job["min_experience"]), step=0.5,
    )
    education_text = st.text_input("Accepted education keywords", value=", ".join(sample_job["education_keywords"]))
    st.caption("Change any requirement to trigger a fresh screening and ranking.")


def split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


job = JobDescription(
    title=title.strip() or "Untitled role",
    required_skills=split_csv(required_text),
    preferred_skills=split_csv(preferred_text),
    min_experience=float(min_experience),
    education_keywords=split_csv(education_text),
    responsibilities=sample_job.get("responsibilities", []),
)

resume_docs: list[dict] = []
input_errors: list[str] = []
if use_samples:
    resume_docs = sample_resumes
else:
    for index, uploaded in enumerate(uploaded_files, start=1):
        try:
            raw_text = extract_text_from_bytes(uploaded.getvalue(), uploaded.name)
            resume_docs.append({
                "candidate_id": f"UPLOAD-{index:03d}",
                "filename": uploaded.name,
                "raw_text": raw_text,
            })
        except Exception as exc:
            input_errors.append(f"{uploaded.name}: {exc}")

for error in input_errors:
    st.error(error)

if not resume_docs:
    st.info("Choose the sample dataset or upload at least one PDF, DOCX or TXT resume to begin.")
    st.stop()
if not job.required_skills:
    st.warning("Add at least one required skill for meaningful skill-recall scoring.")

with st.spinner(f"Running the four agents on {len(resume_docs)} resume(s)…"):
    results = run_pipeline(resume_docs, job)

mean_score = sum(item["score"] for item in results) / len(results)
mean_recall = sum(item["match"]["recall"] for item in results) / len(results)
top = results[0]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Candidates screened", len(results))
m2.metric("Top candidate fit", f"{top['score']:.1f}/100")
m3.metric("Average skill recall", f"{mean_recall * 100:.1f}%")
m4.metric("Average fit score", f"{mean_score:.1f}/100")

ranking_tab, reports_tab, evaluation_tab, workflow_tab = st.tabs([
    "🏆 Candidate ranking", "📄 Candidate reports", "🧪 Evaluation & audit", "⚙️ How it works"
])

with ranking_tab:
    st.subheader("Ranked shortlist")
    rows = []
    for rank, item in enumerate(results, start=1):
        profile, match = item["profile"], item["match"]
        rows.append({
            "Rank": rank,
            "Candidate": profile.name or "Name not provided",
            "Candidate ID": profile.candidate_id,
            "Fit score": item["score"],
            "Required skills": f"{len(match['matched_required'])}/{len(job.required_skills)}",
            "Skill precision": f"{match['precision'] * 100:.0f}%",
            "Skill recall": f"{match['recall'] * 100:.0f}%",
            "Experience": f"{profile.years_experience:g} yrs" if profile.years_experience is not None else "Not stated",
            "Missing information": ", ".join(profile.missing_fields) or "None detected",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Fit score is an explainable decision-support score using the weights in the README. It is not a hiring decision.")
    st.subheader("Fit score by candidate")
    chart_data = pd.DataFrame({
        "Candidate": [x["profile"].name or x["candidate_id"] for x in results],
        "Fit score": [x["score"] for x in results],
    }).set_index("Candidate")
    st.bar_chart(chart_data)

with reports_tab:
    st.subheader("Candidate evaluation reports")
    candidate_ids = [item["candidate_id"] for item in results]
    labels = {
        item["candidate_id"]: f"{item['report']['rank']}. {item['report']['candidate_name']} ({item['candidate_id']})"
        for item in results
    }
    selected_id = st.selectbox("Choose a candidate", candidate_ids, format_func=lambda cid: labels[cid])
    selected = next(item for item in results if item["candidate_id"] == selected_id)
    report = selected["report"]
    st.markdown(f"### {report['candidate_name']} · #{report['rank']} · {report['overall_score']:.1f}/100")
    st.write(report["summary"])
    st.info(report["recommendation"] + " · Human review required")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Matched required skills**")
        st.write(", ".join(report["matched_required_skills"]) or "None")
        st.markdown("**Matched preferred skills**")
        st.write(", ".join(report["matched_preferred_skills"]) or "None")
        st.markdown("**Missing required skills**")
        st.write(", ".join(report["missing_required_skills"]) or "None")
    with c2:
        st.markdown("**Missing information flags**")
        st.write(", ".join(report["missing_information"]) or "None detected")
        st.markdown("**Experience / education**")
        exp_text = f"{report['experience_years']} years" if report["experience_years"] is not None else "Not stated"
        st.write(f"{exp_text} · {report['education'] or 'Not stated'}")
        st.markdown("**Other extracted skills**")
        st.write(", ".join(report["other_extracted_skills"]) or "None")
    st.markdown("**Score breakdown**")
    st.json(report["score_breakdown"])
    st.markdown("**Source evidence**")
    evidence = report.get("evidence", {})
    populated_evidence = {key: value for key, value in evidence.items() if value}
    for field_name, snippets in populated_evidence.items():
        st.write(f"**{field_name.replace('_', ' ').title()}:** " + " · ".join(snippets))
    if not populated_evidence:
        st.caption("No direct text evidence was captured for this profile.")
    st.download_button(
        "Download candidate report (JSON)",
        data=json.dumps(report, indent=2, ensure_ascii=False),
        file_name=f"{selected_id.lower()}_evaluation.json",
        mime="application/json",
    )

with evaluation_tab:
    st.subheader("Quality checks")
    if use_samples:
        with (DATA / "ground_truth.json").open(encoding="utf-8") as handle:
            ground_truth = json.load(handle)
        metrics = evaluate_results(results, ground_truth)
        st.warning("These are benchmark results against KRYPT's synthetic demo labels, not the event organisers' hidden ground truth.")
        st.caption(metrics["reference_label"])
        c = st.columns(3)
        c[0].metric("Job-skill precision", f"{metrics['mean_skill_precision'] * 100:.1f}%")
        c[1].metric("Required-skill recall", f"{metrics['mean_skill_recall'] * 100:.1f}%")
        c[2].metric("Ranking NDCG", f"{metrics['ranking_ndcg'] * 100:.1f}%" if metrics["ranking_ndcg"] is not None else "N/A")
        c = st.columns(3)
        c[0].metric("Extraction precision", f"{metrics['extraction_skill_precision'] * 100:.1f}%")
        c[1].metric("Extraction recall", f"{metrics['extraction_skill_recall'] * 100:.1f}%")
        c[2].metric("Report consistency", f"{metrics['report_consistency'] * 100:.1f}%")
        c = st.columns(2)
        c[0].metric("Missing-field precision", f"{metrics['missing_field_precision'] * 100:.1f}%")
        c[1].metric("Missing-field recall", f"{metrics['missing_field_recall'] * 100:.1f}%")
        with st.expander("What do these metrics mean?"):
            st.write(
                "**Job-skill precision:** proportion of extracted candidate skills that match the role. "
                "**Required-skill recall:** proportion of job-required skills found. "
                "**Extraction precision/recall:** extracted skills checked against the synthetic hand-labelled skill reference. "
                "**NDCG:** ranking quality compared with synthetic relevance labels. "
                "**Missing-field precision/recall:** whether absent fields were correctly flagged. "
                "**Report consistency:** whether generated reports agree with their structured profiles and match output."
            )
    else:
        st.info("Upload the organisers' labelled dataset and its reference ranking / expected missing fields to calculate official benchmark accuracy.")
        c = st.columns(2)
        c[0].metric("Job-skill precision", f"{mean(item['match']['precision'] for item in results) * 100:.1f}%")
        c[1].metric("Required-skill recall", f"{mean(item['match']['recall'] for item in results) * 100:.1f}%")
    missing_rows = [
        {"Candidate": item["profile"].name or item["candidate_id"],
         "Missing fields": ", ".join(item["profile"].missing_fields) or "None"}
        for item in results
    ]
    st.markdown("**Missing information audit**")
    st.dataframe(pd.DataFrame(missing_rows), use_container_width=True, hide_index=True)

with workflow_tab:
    st.subheader("Four specialist agents, one orchestrated workflow")
    stages = [
        ("01 · Extraction Agent", "Reads each resume and extracts candidate details, experience, education, skills and missing fields."),
        ("02 · Skill Matching Agent", "Normalizes aliases and custom skills, compares required/preferred skills, and calculates precision / recall."),
        ("03 · Ranking Agent", "Applies an explainable weighted rubric: 65% required skills, 15% preferred skills, 10% experience and 10% education."),
        ("04 · Report Agent", "Generates candidate reports with score breakdown, strengths, gaps, missing information and evidence snippets."),
    ]
    for heading, detail in stages:
        with st.container(border=True):
            st.markdown(f"**{heading}**")
            st.write(detail)
    st.markdown("**Changing requirements**")
    st.write("Edit required/preferred skills, minimum experience or education keywords in the sidebar. The orchestrator re-runs matching, ranking and reports using the new requirements.")
    st.markdown("**Responsible use**")
    st.write("KRYPT does not infer protected characteristics. Treat rankings as decision support, inspect original resumes, and have a human make every hiring decision.")

st.divider()
st.caption("KRYPT · Hackathon MVP · Built for transparent, reproducible resume screening")
