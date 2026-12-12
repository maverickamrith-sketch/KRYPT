from email.message import EmailMessage

import pytest

from src.email_service import (
    SMTPSettings,
    build_candidate_email,
    send_candidate_email,
)


def test_candidate_email_templates_are_personalised_and_neutral():
    subject, body = build_candidate_email(
        "Asha Nair", "Data Analyst", "Application received"
    )
    assert "Data Analyst" in subject
    assert "Asha Nair" in body
    assert "received your application" in body
    assert "rejected" not in body.lower()


def test_interview_email_requires_explicitly_selected_template():
    subject, body = build_candidate_email(
        "Asha Nair", "Data Analyst", "Interview invitation"
    )
    assert "interview" in subject.lower()
    assert "invite you to an interview" in body


def test_additional_information_email_mentions_missing_fields():
    _, body = build_candidate_email(
        "Asha Nair", "Data Analyst", "Request additional information",
        ["email", "experience"],
    )
    assert "email, experience" in body


def test_unknown_email_template_is_rejected():
    with pytest.raises(ValueError):
        build_candidate_email("Asha", "Engineer", "Reject candidate")


def test_send_email_uses_tls_and_authenticated_smtp():
    captured = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            captured["connection"] = (host, port, timeout)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self, context=None):
            captured["tls"] = context is not None

        def login(self, username, password):
            captured["login"] = (username, password)

        def send_message(self, message):
            assert isinstance(message, EmailMessage)
            captured["message"] = message

    settings = SMTPSettings(
        host="smtp.example.com", port=587, username="sender@example.com",
        password="test-secret", from_email="sender@example.com", use_tls=True,
    )
    send_candidate_email(
        "candidate@example.com", "Application received", "Hello",
        settings, smtp_factory=FakeSMTP,
    )
    assert captured["connection"] == ("smtp.example.com", 587, 20)
    assert captured["tls"] is True
    assert captured["login"] == ("sender@example.com", "test-secret")
    assert captured["message"]["To"] == "candidate@example.com"


def test_send_email_refuses_invalid_recipient_and_unconfigured_smtp():
    settings = SMTPSettings("", 587, "", "", "")
    with pytest.raises(ValueError):
        send_candidate_email("not-an-email", "Subject", "Body", settings)
    with pytest.raises(ValueError):
        send_candidate_email("candidate@example.com", "Subject", "Body", settings)


def test_single_resume_accuracy_uses_manual_ground_truth_labels():
    from src.evaluation import evaluate_single_resume_match

    result = evaluate_single_resume_match(
        predicted_required_skills=["Python", "SQL"],
        expected_present_skills=["Python", "Machine Learning"],
        required_skills=["Python", "Machine Learning", "SQL", "Statistics"],
    )
    assert result["confusion"] == {
        "true_positive": 1,
        "false_positive": 1,
        "false_negative": 1,
        "true_negative": 1,
        "total_pairs": 4,
    }
    assert result["accuracy"] == 0.5
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5
    assert {row["skill"] for row in result["rows"]} == {
        "Python", "Machine Learning", "SQL", "Statistics"
    }



def test_streamlit_app_source_parses():
    import ast
    from pathlib import Path

    source = Path(__file__).parents[1] / "app.py"
    ast.parse(source.read_text(encoding="utf-8"), filename=str(source))



def test_smtp_settings_are_loaded_from_local_environment(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USERNAME", "sender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "not-a-real-password")
    monkeypatch.setenv("SMTP_FROM_EMAIL", "sender@example.com")
    monkeypatch.setenv("SMTP_USE_TLS", "true")
    monkeypatch.setenv("SMTP_USE_SSL", "false")

    settings = SMTPSettings.from_env()
    assert settings.is_configured is True
    assert settings.host == "smtp.example.com"
    assert settings.port == 587
    assert settings.use_tls is True
    assert settings.use_ssl is False
