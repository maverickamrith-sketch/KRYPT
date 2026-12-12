"""Human-reviewed candidate email drafts and SMTP delivery."""
from __future__ import annotations

from dataclasses import dataclass
from email.message import EmailMessage
import os
import re
import smtplib
import ssl
from typing import Any


EMAIL_RE = re.compile(r"^[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+$", re.I)


@dataclass(frozen=True)
class SMTPSettings:
    host: str
    port: int
    username: str
    password: str
    from_email: str
    use_tls: bool = True
    use_ssl: bool = False

    @property
    def is_configured(self) -> bool:
        return bool(
            self.host.strip()
            and self.username.strip()
            and self.password
            and EMAIL_RE.fullmatch(self.from_email.strip())
            and 1 <= self.port <= 65535
            and not (self.use_tls and self.use_ssl)
        )

    @classmethod
    def from_env(cls) -> "SMTPSettings":
        port_text = os.getenv("SMTP_PORT", "587").strip()
        try:
            port = int(port_text)
        except ValueError as exc:
            raise ValueError("SMTP_PORT must be a valid integer.") from exc
        use_ssl = os.getenv("SMTP_USE_SSL", "false").strip().lower() in {"1", "true", "yes", "on"}
        use_tls = os.getenv("SMTP_USE_TLS", "true").strip().lower() in {"1", "true", "yes", "on"}
        settings = cls(
            host=os.getenv("SMTP_HOST", "").strip(),
            port=port,
            username=os.getenv("SMTP_USERNAME", "").strip(),
            password=os.getenv("SMTP_PASSWORD", ""),
            from_email=os.getenv("SMTP_FROM_EMAIL", "").strip(),
            use_tls=use_tls,
            use_ssl=use_ssl,
        )
        if settings.use_tls and settings.use_ssl:
            raise ValueError("Choose either SMTP_USE_TLS=true or SMTP_USE_SSL=true, not both.")
        return settings


def build_candidate_email(
    candidate_name: str,
    job_title: str,
    email_kind: str,
    missing_information: list[str] | None = None,
) -> tuple[str, str]:
    """Create editable, neutral templates; never infer rejection from model scores."""
    name = (candidate_name or "there").strip()
    role = (job_title or "the advertised role").strip()
    if email_kind == "Application received":
        subject = f"Application received — {role}"
        body = (
            f"Hello {name},\n\n"
            f"Thank you for your interest in the {role} position. We have received your application "
            "and the hiring team will review it. We will contact you if there are any updates or next steps.\n\n"
            "Kind regards,\nHiring Team"
        )
    elif email_kind == "Interview invitation":
        subject = f"Invitation to interview — {role}"
        body = (
            f"Hello {name},\n\n"
            f"We would like to invite you to an interview to discuss the {role} position. "
            "Please reply with your availability so the hiring team can coordinate a suitable time.\n\n"
            "Kind regards,\nHiring Team"
        )
    elif email_kind == "Request additional information":
        subject = f"Additional information requested — {role}"
        fields = sorted(set(missing_information or []))
        detail = (
            "To help complete our review, could you please clarify the following details: "
            + ", ".join(fields) + "."
            if fields else
            "To help complete our review, could you please share any additional details about your relevant experience and projects?"
        )
        body = (
            f"Hello {name},\n\n{detail} "
            "Please share only information relevant to your application.\n\n"
            "Kind regards,\nHiring Team"
        )
    else:
        raise ValueError("Unsupported email template.")
    return subject, body


def send_candidate_email(
    recipient: str,
    subject: str,
    body: str,
    settings: SMTPSettings,
    timeout: int = 20,
    smtp_factory: Any = None,
    smtp_ssl_factory: Any = None,
) -> None:
    """Send one candidate email. Caller must obtain explicit human approval first."""
    recipient = (recipient or "").strip()
    subject = (subject or "").strip()
    if not EMAIL_RE.fullmatch(recipient):
        raise ValueError("Enter a valid recipient email address.")
    if not subject or not (body or "").strip():
        raise ValueError("Email subject and message cannot be empty.")
    if not settings.is_configured:
        raise ValueError("SMTP is not fully configured. Check the local .env settings.")

    message = EmailMessage()
    message["From"] = settings.from_email
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)

    if settings.use_ssl:
        factory = smtp_ssl_factory or smtplib.SMTP_SSL
        with factory(settings.host, settings.port, timeout=timeout, context=ssl.create_default_context()) as server:
            server.login(settings.username, settings.password)
            server.send_message(message)
    else:
        factory = smtp_factory or smtplib.SMTP
        with factory(settings.host, settings.port, timeout=timeout) as server:
            if settings.use_tls:
                server.starttls(context=ssl.create_default_context())
            server.login(settings.username, settings.password)
            server.send_message(message)
