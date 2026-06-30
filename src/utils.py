import re


def extract_log_context(log_message):
    status_match = re.search(r"\b([1-5]\d{2})\b", log_message)
    service_match = re.search(r"\[([^\]]+)\]", log_message)  # captures the first bracketed token which is typically the service name
    severity_match = re.search(r"^(CRITICAL|ERROR|WARN|INFO)", log_message)

    return {
        "status_code": status_match.group(1) if status_match else None,
        "service": service_match.group(1) if service_match else None,
        "severity_tag": severity_match.group(1) if severity_match else None,
    }

def format_summary_for_display(summary):
    lines = [
        f"Issue:            {summary['issue']}",
        f"Likely Cause:     {summary['likely_cause']}",
        f"Suggested Action: {summary['suggested_action']}",
        f"Confidence:       {summary['confidence']:.1%}",
        f"(generated via: {summary['source']})",
    ]
    return "\n".join(lines)

def truncate_text(text: str, max_chars: int = 80) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars - 1].rstrip() + "…"