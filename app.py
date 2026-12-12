from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import pandas as pd
import streamlit as st

from src.evaluation import evaluate_results, evaluate_single_resume_match
from src.gemini_client import GeminiService
from src.extraction_agent import extract_text_from_bytes
from src.models import JobDescription
from src.orchestrator import ResumeScreeningOrchestrator
from src.skills import canonicalize_skills
from src.email_service import SMTPSettings, build_candidate_email, send_candidate_email

ROOT = Path(__file__).parent
DATA = ROOT / "data"

st.set_page_config(page_title="KRYPT | Multi-Agent Resume Intelligence", page_icon="🧭", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
div[data-testid="stMetric"] {background: rgba(120,120,120,.08); padding: 14px; border-radius: 12px;}
.flow-arrow {text-align:center; font-size:1.6rem; color:#9299a5; margin:.1rem 0;}
</style>
""", unsafe_allow_html=True)

with (DATA / "sample_job_description.json").open(encoding="utf-8") as handle:
    sample_job = json.load(handle)
with (DATA / "sample_resumes.json").open(encoding="utf-8") as handle:
    sample_resumes = json.load(handle)

gemini_service = GeminiService()

st.title("🧭 KRYPT")
st.caption("Multi-Agent AI Resume Screening · Orchestrate → Research → Analyse → Execute → Validate")
st.write("One job description. A batch of resumes. Four specialist agents coordinated by an Orchestrator, sharing evidence and checking one another before producing the final verified shortlist.")

with st.sidebar:
    st.header("Screening input")
    input_mode = st.radio(
        "Resume input mode",
        options=["15 sample resumes", "Upload resume batch", "Test a single resume"],
        index=0,
        help="Use the included demo set, upload several resumes, or test one resume against this job description.",
    )
    use_samples = input_mode == "15 sample resumes"
    is_single_resume = input_mode == "Test a single resume"
    uploaded_files = []
    single_uploaded_file = None
    if input_mode == "Upload resume batch":
        uploaded_files = st.file_uploader(
            "Upload resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True,
            help="Text-based PDFs, DOCX and TXT are supported. Scanned PDFs need OCR first.",
            key="krypt_batch_resume_uploader",
        ) or []
    elif is_single_resume:
        single_uploaded_file = st.file_uploader(
            "Upload one resume", type=["pdf", "docx", "txt"], accept_multiple_files=False,
            help="Upload one text-based PDF, DOCX or TXT file. Scanned PDFs need OCR first.",
            key="krypt_single_resume_uploader",
        )
    st.divider()
    title = st.text_input("Job title", value=sample_job["title"])
    required_text = st.text_area("Required skills (comma-separated)", value=", ".join(sample_job["required_skills"]), height=90)
    preferred_text = st.text_area("Preferred skills (comma-separated)", value=", ".join(sample_job["preferred_skills"]), height=90)
    min_experience = st.number_input("Minimum experience (years)", min_value=0.0, max_value=50.0,
        value=float(sample_job["min_experience"]), step=0.5)
    education_text = st.text_input("Accepted education keywords", value=", ".join(sample_job["education_keywords"]))
    st.caption("Changing job requirements triggers a fresh analysis and ranking of the same resume batch.")
    st.divider()
    st.subheader("Google Gemini LLM")
    if gemini_service.enabled:
        st.success(f"Gemini configured · {gemini_service.model}")
    else:
        st.warning("Gemini API key not configured. KRYPT will use deterministic fallback.")
        st.caption("Copy .env.example to .env and add GEMINI_API_KEY.")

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
elif input_mode == "Upload resume batch":
    for index, uploaded in enumerate(uploaded_files, start=1):
        try:
            raw_text = extract_text_from_bytes(uploaded.getvalue(), uploaded.name)
            resume_docs.append({"candidate_id": f"UPLOAD-{index:03d}", "filename": uploaded.name, "raw_text": raw_text})
        except Exception as exc:
            input_errors.append(f"{uploaded.name}: {exc}")
elif is_single_resume and single_uploaded_file is not None:
    try:
        raw_text = extract_text_from_bytes(single_uploaded_file.getvalue(), single_uploaded_file.name)
        resume_docs.append({
            "candidate_id": "SINGLE-001",
            "filename": single_uploaded_file.name,
            "raw_text": raw_text,
        })
    except Exception as exc:
        input_errors.append(f"{single_uploaded_file.name}: {exc}")

for error in input_errors:
    st.error(error)
if not resume_docs:
    if is_single_resume:
        st.info("Upload one PDF, DOCX or TXT resume in the sidebar to start the single-resume test.")
    elif input_mode == "Upload resume batch":
        st.info("Upload at least one PDF, DOCX or TXT resume in the sidebar to start batch screening.")
    else:
        st.info("Choose the sample resume set or upload resumes to begin.")
    st.stop()
if not job.required_skills:
    st.warning("Add at least one required skill for meaningful required-skill recall scoring.")

orchestrator = ResumeScreeningOrchestrator(gemini_service=gemini_service)
with st.spinner(f"Orchestrator coordinating four agents across {len(resume_docs)} resume(s)…"):
    results = orchestrator.run(resume_docs, job)
run_info = orchestrator.last_run
llm_status = run_info.get("llm", gemini_service.status())
board = run_info.get("task_board", {})
validation = run_info.get("validation", {})
mean_score = mean(item["score"] for item in results)
mean_recall = mean(item["match"]["recall"] for item in results)
top = results[0]

if llm_status.get("requests_succeeded", 0):
    st.success(f"Google Gemini is active ({llm_status.get('model')}). {llm_status.get('requests_succeeded')} LLM request(s) succeeded in this run.")
    st.caption("Resume text is sent to Google Gemini for contextual extraction and experience analysis. Use fictional/demo data unless you have permission and have reviewed Google's data terms.")
elif llm_status.get("configured"):
    st.warning("Gemini key detected, but an LLM request failed. Deterministic analysis was used for the affected stage.")
    if llm_status.get("last_error"):
        st.caption(llm_status["last_error"])
else:
    st.info("Gemini is not configured yet. This run uses deterministic Python extraction and analysis; add your key locally to enable Gemini.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Candidates screened", len(results))
m2.metric("Top candidate fit", f"{top['score']:.1f}/100")
m3.metric("Average required-skill recall", f"{mean_recall * 100:.1f}%")
m4.metric("Final pipeline status", "Verified" if run_info.get("status") == "verified" else "Review flagged")

ranking_tab, reports_tab, single_resume_tab, what_if_tab, evaluation_tab, architecture_tab = st.tabs([
    "🏆 Candidate ranking", "📄 Candidate reports", "🧪 Single Resume Lab",
    "🔬 What-If Simulator", "🧪 Evaluation & audit", "🏗️ Agent architecture"
])

with ranking_tab:
    st.subheader("Final candidate ranking")
    rows = []
    for rank, item in enumerate(results, start=1):
        profile, match = item["profile"], item["match"]
        insights = item.get("experience_analysis", {})
        rows.append({
            "Rank": rank,
            "Candidate": profile.name or "Name not provided",
            "Candidate ID": profile.candidate_id,
            "Fit score": item["score"],
            "Required skills": f"{len(match['matched_required'])}/{len(job.required_skills)}",
            "Skill precision": f"{match['precision'] * 100:.0f}%",
            "Skill recall": f"{match['recall'] * 100:.0f}%",
            "Experience": f"{profile.years_experience:g} yrs" if profile.years_experience is not None else "Not stated",
            "Experience relevance": insights.get("relevance_label", "Not assessed"),
            "Missing information": ", ".join(profile.missing_fields) or "None detected",
            "Validation": item.get("final_status", "pending"),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Fit score is a transparent decision-support score, not a hiring decision. Potentially unrelated experience is surfaced for human review and is not used as a protected-trait proxy.")
    st.subheader("Fit score by candidate")
    chart_data = pd.DataFrame({"Candidate": [x["profile"].name or x["candidate_id"] for x in results],
        "Fit score": [x["score"] for x in results]}).set_index("Candidate")
    st.bar_chart(chart_data)

with reports_tab:
    st.subheader("Candidate evaluation reports")
    candidate_ids = [item["candidate_id"] for item in results]
    labels = {item["candidate_id"]: f"{item['report']['rank']}. {item['report']['candidate_name']} ({item['candidate_id']})" for item in results}
    selected_id = st.selectbox("Choose a candidate", candidate_ids, format_func=lambda cid: labels[cid])
    selected = next(item for item in results if item["candidate_id"] == selected_id)
    profile = selected["profile"]
    report = selected["report"]
    st.markdown(f"### {report['candidate_name']} · #{report['rank']} · {report['overall_score']:.1f}/100")
    st.write(report["summary"])
    if selected.get("validation", {}).get("status") == "verified":
        st.success("Validator passed the candidate's source, match and report checks.")
    else:
        st.warning("Human review required: " + "; ".join(issue["issue"] for issue in selected.get("validation", {}).get("issues", [])))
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
    st.markdown("**Experience relevance analysis**")
    exp_analysis = report.get("experience_analysis", {})
    st.write(exp_analysis.get("relevance_label", "Not assessed"))
    if exp_analysis.get("analysis_method") == "gemini_with_source_verified_quotes":
        st.caption("Contextual analysis by Google Gemini; every displayed quote is independently checked against the original resume.")
        if exp_analysis.get("llm_rationale"):
            st.write(exp_analysis["llm_rationale"])
    else:
        st.caption("Deterministic fallback analysis.")
    if exp_analysis.get("relevant_experience_snippets"):
        st.markdown("Relevant experience evidence")
        for snippet in exp_analysis["relevant_experience_snippets"]:
            st.write(f"• {snippet}")
    if exp_analysis.get("potentially_unrelated_experience"):
        st.markdown("Potentially unrelated experience — human review")
        for snippet in exp_analysis["potentially_unrelated_experience"]:
            st.write(f"• {snippet}")
    st.markdown("### 🪪 Evidence Passport")
    st.caption("Every verified skill is linked to an exact quote from the candidate's resume. 'Not evidenced' means the submitted resume did not prove it; it does not prove the candidate lacks the skill.")
    passport_rows = [
        {
            "Requirement": entry["skill"],
            "Type": entry["category"],
            "Status": entry["status"],
            "Source evidence": " | ".join(entry["evidence"]) or "No supporting quote found",
        }
        for entry in report.get("evidence_passport", [])
    ]
    if passport_rows:
        st.dataframe(pd.DataFrame(passport_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No skill requirements were supplied for this role.")
    with st.expander("Evidence for every extracted skill"):
        extracted_rows = [
            {"Skill": entry["skill"], "Status": entry["status"], "Exact resume evidence": " | ".join(entry["evidence"]) or "No direct quote found"}
            for entry in report.get("extracted_skill_evidence", [])
        ]
        st.dataframe(pd.DataFrame(extracted_rows), use_container_width=True, hide_index=True)

    transferable = report.get("transferable_skill_insights", [])
    st.markdown("### 🔗 Transferable Skill Intelligence")
    st.caption("Gemini may identify adjacent experience that could transfer to a missing job skill. These are hypotheses for human review, not verified skills, and they never increase the candidate's score.")
    if transferable:
        for suggestion in transferable:
            with st.container(border=True):
                st.markdown(f"**{suggestion['target_skill']}** ← potentially related to **{suggestion['related_skill']}**")
                st.write(suggestion["explanation"])
                st.caption("Source evidence: " + suggestion["evidence"])
                st.caption("Potential transfer only · Not counted as a match · No ranking impact")
    else:
        st.info("No source-supported transferable-skill suggestions were returned for this candidate. Gemini must be configured for contextual suggestions.")

    st.markdown("**Score breakdown**")
    st.json(report["score_breakdown"])
    st.markdown("**Source evidence collected by Researcher Agent**")
    evidence = report.get("evidence", {})
    populated_evidence = {key: value for key, value in evidence.items() if value}
    for field_name, snippets in populated_evidence.items():
        st.write(f"**{field_name.replace('_', ' ').title()}:** " + " · ".join(snippets))
    if not populated_evidence:
        st.caption("No direct text evidence was captured for this profile.")
    st.download_button("Download candidate report (JSON)", data=json.dumps(report, indent=2, ensure_ascii=False),
        file_name=f"{selected_id.lower()}_evaluation.json", mime="application/json")

    st.markdown("### ✉️ Candidate email")
    st.caption("KRYPT prepares a personalised draft. Review and edit it before sending. Emails are never sent automatically from a ranking or score.")
    try:
        smtp_settings = SMTPSettings.from_env()
        smtp_configured = smtp_settings.is_configured
        smtp_config_error = None
    except ValueError as exc:
        smtp_settings = None
        smtp_configured = False
        smtp_config_error = str(exc)

    email_recipient = st.text_input(
        "Recipient email address",
        value=profile.email or "",
        key=f"krypt_email_recipient_{selected_id}",
        help="Pre-filled from the resume when available. Verify or correct it before sending.",
    )
    if not profile.email:
        st.warning("No valid email address was extracted. Enter and verify the recipient address manually.")
    if smtp_config_error:
        st.error(f"Email configuration issue: {smtp_config_error}")
    elif not smtp_configured:
        st.info("Email sending is not configured. Add SMTP settings to your local .env file; see .env.example. You can still review and download the draft below.")
    else:
        st.success("SMTP is configured. Sending still requires your review and explicit confirmation.")

    email_kind = st.selectbox(
        "Email template",
        ["Application received", "Interview invitation", "Request additional information"],
        key=f"krypt_email_kind_{selected_id}",
        help="Choose the message appropriate to a decision made by your hiring team. KRYPT does not send rejection messages based on model scores.",
    )
    default_subject, default_body = build_candidate_email(
        candidate_name=profile.name or "there",
        job_title=job.title,
        email_kind=email_kind,
        missing_information=profile.missing_fields,
    )
    with st.form(f"krypt_email_form_{selected_id}"):
        email_subject = st.text_input(
            "Subject", value=default_subject,
            key=f"krypt_email_subject_{selected_id}_{email_kind}",
        )
        email_body = st.text_area(
            "Message", value=default_body, height=220,
            key=f"krypt_email_body_{selected_id}_{email_kind}",
        )
        reviewed = st.checkbox(
            "I have checked the recipient, content and hiring decision, and approve sending this email.",
            key=f"krypt_email_reviewed_{selected_id}_{email_kind}",
        )
        send_clicked = st.form_submit_button(
            "Send reviewed email",
            type="primary",
            use_container_width=True,
            disabled=not smtp_configured,
        )
    st.download_button(
        "Download email draft (.txt)",
        data=f"To: {email_recipient}\nSubject: {email_subject}\n\n{email_body}",
        file_name=f"{selected_id.lower()}_email_draft.txt",
        mime="text/plain",
        key=f"krypt_email_draft_download_{selected_id}",
    )
    if send_clicked:
        if not reviewed:
            st.error("Please review the recipient and message and tick the approval checkbox before sending.")
        else:
            try:
                send_candidate_email(
                    recipient=email_recipient,
                    subject=email_subject,
                    body=email_body,
                    settings=smtp_settings,
                )
                st.success(f"Email sent to {email_recipient}.")
            except Exception as exc:
                st.error(f"Email could not be sent: {exc}")

with single_resume_tab:
    st.subheader("Single Resume Accuracy Lab")
    if not is_single_resume:
        st.info("Choose **Test a single resume** in the sidebar and upload one resume to use this lab.")
    else:
        single_result = results[0]
        single_profile = single_result["profile"]
        single_match = single_result["match"]
        st.markdown(f"### {single_profile.name or single_profile.filename}")
        s1, s2, s3 = st.columns(3)
        s1.metric("Role fit score", f"{single_result['score']:.1f}/100")
        s2.metric("Required skills matched", f"{len(single_match['matched_required'])}/{len(job.required_skills)}")
        s3.metric("Required-skill coverage", f"{single_match['recall'] * 100:.1f}%")
        st.caption("Fit score and coverage describe this resume's match to the current role. They are not accuracy measurements.")

        passport_rows = [
            {
                "Required skill": row["skill"],
                "Model result": row["status"],
                "Evidence from uploaded resume": " | ".join(row["evidence"]) or "No direct quote found",
            }
            for row in single_result["report"].get("evidence_passport", [])
            if row.get("category") == "Required"
        ]
        st.markdown("**Required-skill evidence check**")
        st.dataframe(pd.DataFrame(passport_rows), use_container_width=True, hide_index=True)

        st.markdown("### Calculate actual matching accuracy")
        st.write("Enter the skills you have independently checked are genuinely present in this resume. KRYPT compares those reference labels with its predictions for the current job's required skills.")
        expected_skills_text = st.text_area(
            "Verified skills present in this resume (comma-separated)",
            placeholder="Python, SQL, Machine Learning, Scikit-learn",
            key="krypt_single_ground_truth_skills",
            help="Use manual/source-verified labels. Leave blank to see match coverage only; accuracy cannot be calculated without reference labels.",
        )
        expected_skills = canonicalize_skills(split_csv(expected_skills_text))
        if not expected_skills:
            st.info("Add independently verified skill labels above to calculate accuracy, precision, recall and F1. This avoids treating the model's own output as its answer key.")
        else:
            single_metrics = evaluate_single_resume_match(
                predicted_required_skills=single_match["matched_required"],
                expected_present_skills=expected_skills,
                required_skills=job.required_skills,
            )
            metric_cols = st.columns(4)
            metric_cols[0].metric(
                "Accuracy",
                f"{single_metrics['accuracy'] * 100:.1f}%" if single_metrics["accuracy"] is not None else "N/A",
            )
            metric_cols[1].metric("Precision", f"{single_metrics['precision'] * 100:.1f}%")
            metric_cols[2].metric("Recall", f"{single_metrics['recall'] * 100:.1f}%")
            metric_cols[3].metric("F1 score", f"{single_metrics['f1'] * 100:.1f}%")
            cm = single_metrics["confusion"]
            st.caption(
                f"True positives: {cm['true_positive']} · False positives: {cm['false_positive']} · "
                f"False negatives: {cm['false_negative']} · True negatives: {cm['true_negative']} · "
                f"Required-skill checks: {cm['total_pairs']}"
            )
            st.dataframe(pd.DataFrame(single_metrics["rows"]), use_container_width=True, hide_index=True)
            st.warning("These metrics are only as reliable as the manually verified labels you entered. They measure required-skill matching for this one resume and this one job, not hiring success or general model accuracy.")

with what_if_tab:
    st.subheader("What-If Recruitment Simulator")
    st.write("Change the job requirements and see how the same 15 resumes move in the shortlist. The simulator runs the same orchestrated workflow again and compares candidate ranks and scores.")
    baseline_signature = json.dumps({
        "title": job.title,
        "required": job.required_skills,
        "preferred": job.preferred_skills,
        "experience": job.min_experience,
        "education": job.education_keywords,
    }, sort_keys=True)
    with st.form("krypt_what_if_form"):
        scenario_title = st.text_input("Scenario job title", value="Java Systems Engineer")
        scenario_required = st.text_input("Scenario required skills", value="Java, C++")
        scenario_preferred = st.text_input("Scenario preferred skills", value="Git")
        scenario_experience = st.number_input("Scenario minimum experience (years)", min_value=0.0, max_value=50.0, value=1.0, step=0.5)
        scenario_education = st.text_input("Scenario accepted education keywords", value="computer science, information technology, engineering")
        simulate = st.form_submit_button("Run What-If Simulation", type="primary", use_container_width=True)

    if simulate:
        simulated_job = JobDescription(
            title=scenario_title.strip() or "Alternative role",
            required_skills=split_csv(scenario_required),
            preferred_skills=split_csv(scenario_preferred),
            min_experience=float(scenario_experience),
            education_keywords=split_csv(scenario_education),
            responsibilities=sample_job.get("responsibilities", []),
        )
        with st.spinner("Re-running all four agents on the same resume batch…"):
            simulated_orchestrator = ResumeScreeningOrchestrator(gemini_service=GeminiService())
            simulated_results = simulated_orchestrator.run(resume_docs, simulated_job)
        from src.what_if import compare_rankings
        st.session_state["krypt_what_if_result"] = {
            "baseline_signature": baseline_signature,
            "scenario": {
                "title": simulated_job.title,
                "required_skills": simulated_job.required_skills,
                "preferred_skills": simulated_job.preferred_skills,
                "min_experience": simulated_job.min_experience,
                "education_keywords": simulated_job.education_keywords,
            },
            "comparison": compare_rankings(results, simulated_results),
            "gemini_status": simulated_orchestrator.last_run.get("llm", {}),
        }

    saved_scenario = st.session_state.get("krypt_what_if_result")
    if saved_scenario and saved_scenario.get("baseline_signature") == baseline_signature:
        scenario = saved_scenario["scenario"]
        st.success(f"Scenario completed: {scenario['title']}")
        st.caption(
            "Changed requirements: "
            + ", ".join(scenario["required_skills"])
            + (" · Preferred: " + ", ".join(scenario["preferred_skills"]) if scenario["preferred_skills"] else "")
        )
        comparison = saved_scenario["comparison"]
        moved_up = sum(1 for row in comparison if row["rank_movement"] is not None and row["rank_movement"] > 0)
        moved_down = sum(1 for row in comparison if row["rank_movement"] is not None and row["rank_movement"] < 0)
        stayed = sum(1 for row in comparison if row["rank_movement"] == 0)
        a, b, d = st.columns(3)
        a.metric("Candidates moved up", moved_up)
        b.metric("Candidates moved down", moved_down)
        d.metric("No rank change", stayed)
        names = {item["candidate_id"]: item["profile"].name or item["candidate_id"] for item in results}
        table_rows = [{
            "Candidate": names.get(row["candidate_id"], row["candidate_id"]),
            "Candidate ID": row["candidate_id"],
            "Previous rank": row["current_rank"],
            "New rank": row["scenario_rank"],
            "Rank movement": row["movement_label"],
            "Previous score": row["current_score"],
            "New score": row["scenario_score"],
            "Score change": row["score_delta"],
        } for row in comparison]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
        before_top = next((names.get(row["candidate_id"], row["candidate_id"]) for row in comparison if row["current_rank"] == 1), "N/A")
        after_top = next((names.get(row["candidate_id"], row["candidate_id"]) for row in comparison if row["scenario_rank"] == 1), "N/A")
        st.info(f"Top candidate changed from **{before_top}** to **{after_top}** under the new requirements.")
        st.caption("The score delta reflects only the configured deterministic rubric. Transferable-skill suggestions are not included in scores.")
        if saved_scenario.get("gemini_status", {}).get("requests_succeeded", 0):
            st.caption("Gemini also re-analysed the scenario. LLM calls: " + str(saved_scenario["gemini_status"]["requests_succeeded"]))
    elif saved_scenario:
        st.warning("The original job requirements changed after this simulation. Run the scenario again to compare against the current baseline.")
    else:
        st.info("No scenario run yet. Submit the form above to compare a new role against the current shortlist.")

with evaluation_tab:
    st.subheader("Validator results and benchmark metrics")
    if run_info.get("status") == "verified":
        st.success("Orchestrator Review completed: all validator checks passed.")
    else:
        st.warning(f"Orchestrator Review completed with {len(validation.get('issues', []))} warning(s). Inspect the validator findings below.")
    checks = validation.get("checks", {})
    check_cols = st.columns(4)
    check_cols[0].metric("Source-supported profiles", f"{checks.get('source_supported_fields', 0)}/{len(results)}")
    check_cols[1].metric("Skill mentions supported", f"{checks.get('skill_mentions_supported', 0)}/{len(results)}")
    check_cols[2].metric("Evidence Passport checks", f"{checks.get('skill_evidence_passport_supported', 0)}/{len(results)}")
    check_cols[3].metric("Report consistency", f"{checks.get('rank_score_report_consistent', 0)}/{len(results)}")
    second_checks = st.columns(2)
    second_checks[0].metric("Analyst evidence supported", f"{checks.get('experience_evidence_supported', 0)}/{len(results)}")
    second_checks[1].metric("Transferable suggestions supported", f"{checks.get('transferable_suggestions_supported', 0)}/{len(results)}")
    if validation.get("issues"):
        st.markdown("**Validation warnings**")
        st.dataframe(pd.DataFrame(validation["issues"]), use_container_width=True, hide_index=True)
    else:
        st.write("No validation warnings were returned.")

    if use_samples:
        with (DATA / "ground_truth.json").open(encoding="utf-8") as handle:
            ground_truth = json.load(handle)
        metrics = evaluate_results(results, ground_truth)
        st.divider()
        st.warning("Benchmark values below use KRYPT's synthetic demo labels, not the event organisers' hidden ground truth.")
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
    else:
        if is_single_resume:
            st.info("For a single uploaded resume, add independently verified skill labels in the Single Resume Lab to calculate per-resume accuracy.")
        else:
            st.info("Upload an independently labelled benchmark dataset and reference ranking / expected missing fields to calculate benchmark accuracy.")
        c = st.columns(2)
        c[0].metric("Job-skill precision", f"{mean(item['match']['precision'] for item in results) * 100:.1f}%")
        c[1].metric("Required-skill recall", f"{mean(item['match']['recall'] for item in results) * 100:.1f}%")

    missing_rows = [{"Candidate": item["profile"].name or item["candidate_id"],
        "Missing fields": ", ".join(item["profile"].missing_fields) or "None"} for item in results]
    st.markdown("**Missing information audit**")
    st.dataframe(pd.DataFrame(missing_rows), use_container_width=True, hide_index=True)

with architecture_tab:
    st.subheader("Multi-Agent AI Architecture")
    st.caption("This live run follows the architecture supplied by your team.")

    with st.container(border=True):
        st.markdown("### 🔵 USER INPUT / PROBLEM STATEMENT")
        st.write(f"**Job:** {job.title}")
        st.write(f"**Resume batch:** {len(resume_docs)} resumes · {len(job.required_skills)} required skills · {len(job.preferred_skills)} preferred skills")

    st.markdown('<div class="flow-arrow">↓</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("### 🟣 ORCHESTRATOR AGENT")
        st.caption("Team coordinator")
        st.write("Understands the goal, delegates the work, coordinates agents, and tracks progress.")
        st.caption(f"Gemini model: {llm_status.get('model')} · Successful requests: {llm_status.get('requests_succeeded', 0)} · Failed requests: {llm_status.get('requests_failed', 0)}")
        orch_task = next((task for task in board.get("tasks", []) if task["agent"] == "Orchestrator Agent"), {})
        st.write("Status: " + orch_task.get("status", "unknown"))

    st.markdown('<div class="flow-arrow">↓</div>', unsafe_allow_html=True)
    st.caption("Delegates independent resume and candidate analysis tasks in parallel where possible.")
    agents = [
        ("🧠 Agent 1: Researcher", "Finds information and gathers evidence.", "Uses Gemini to extract candidate facts and skills, building the source-linked Evidence Passport. Deterministic extraction is the fallback.", "Researcher Agent"),
        ("💡 Agent 2: Analyst", "Analyzes data and identifies insights.", "Uses Gemini for contextual experience relevance and transferable-skill hypotheses. Quotes must match the source; suggestions never count as verified skills.", "Analyst Agent"),
        ("🔧 Agent 3: Executor", "Uses tools and performs actual tasks.", "Calculates the deterministic weighted ranking, generates candidate reports and powers the What-If ranking comparison.", "Executor Agent"),
        ("🛡️ Agent 4: Validator", "Checks accuracy, errors and completion.", "Verifies extracted facts, per-skill Evidence Passports, transferable-skill quotes, matching, ranks and reports.", "Validator Agent"),
    ]
    task_by_name = {task["agent"]: task for task in board.get("tasks", [])}
    cols = st.columns(2)
    for index, (heading, strapline, detail, agent_name) in enumerate(agents):
        with cols[index % 2]:
            with st.container(border=True):
                st.markdown(f"### {heading}")
                st.caption(strapline)
                st.write(detail)
                task = task_by_name.get(agent_name, {})
                st.write("Status: " + task.get("status", "unknown"))
                if task.get("summary"):
                    st.caption(task["summary"])

    st.markdown('<div class="flow-arrow">↓</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("### 🟠 SHARED MEMORY / TASK BOARD")
        st.write("Shared task status · Agent outputs · Evidence · Execution history")
        task_rows = [{"Agent": task["agent"], "Status": task["status"],
            "Outputs": task.get("output_count", 0), "Details": task.get("summary", "")}
            for task in board.get("tasks", [])]
        st.dataframe(pd.DataFrame(task_rows), use_container_width=True, hide_index=True)
        st.caption(f"{len(board.get('evidence', []))} evidence entries · {len(board.get('history', []))} execution events recorded")
        with st.expander("View shared evidence and execution history"):
            st.markdown("**Evidence collected**")
            st.dataframe(pd.DataFrame(board.get("evidence", [])), use_container_width=True, hide_index=True)
            st.markdown("**Execution history**")
            st.dataframe(pd.DataFrame(board.get("history", [])), use_container_width=True, hide_index=True)

    st.markdown('<div class="flow-arrow">↓</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("### 🟢 ORCHESTRATOR REVIEW")
        st.write("Combines agent outputs · Resolves report conflicts · Requests or performs corrections")
        review_task = task_by_name.get("Orchestrator Review", {})
        st.write("Status: " + review_task.get("status", "unknown"))
        st.write(review_task.get("summary", "Review has not completed."))

    st.markdown('<div class="flow-arrow">↓</div>', unsafe_allow_html=True)
    final = board.get("final_result", {})
    if final.get("status") == "verified":
        st.success("## ✅ FINAL VERIFIED RESULT\n" + final.get("summary", "All checks passed."))
    elif final.get("status") == "verified_with_warnings":
        st.warning("## ⚠️ FINAL RESULT — HUMAN REVIEW REQUIRED\n" + final.get("summary", "Review warnings before relying on the ranking."))
    else:
        st.error("## ❌ PIPELINE NOT VERIFIED\n" + final.get("summary", "The run did not complete."))

    st.markdown("**Changing requirements**")
    st.write("Change the role's required or preferred skills in the sidebar. The orchestrator starts a new run, so the same 15 resumes are re-analysed, re-ranked, re-validated and re-reported. With a Gemini key configured, the Researcher and Analyst call Gemini again for the updated role.")
    st.markdown("**Responsible use**")
    st.write("KRYPT is decision support. It does not infer protected characteristics, and a human reviewer must make every hiring decision.")

st.divider()
st.caption("KRYPT · Hackathon MVP · Four specialist agents coordinated by one Orchestrator")
