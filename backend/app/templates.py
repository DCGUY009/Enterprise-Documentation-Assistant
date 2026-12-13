BUILT_IN_TEMPLATES = {
    "purpose_led": {
        "label": "Purpose-led documentation",
        "title_prefix": "Documentation",
        "summary": "This document is organized around the user's stated purpose and audience.",
    },
    "step_by_step": {
        "label": "Step-by-step guide",
        "title_prefix": "Procedure",
        "summary": "This guide documents the process shown in the uploaded recording.",
    },
    "sop": {
        "label": "Standard operating procedure",
        "title_prefix": "SOP",
        "summary": "This SOP captures the operational sequence shown in the uploaded recording.",
    },
    "troubleshooting": {
        "label": "Troubleshooting guide",
        "title_prefix": "Troubleshooting",
        "summary": "This guide captures the diagnostic and resolution flow shown in the uploaded recording.",
    },
}


def normalize_template(template: str | None) -> str:
    if template in BUILT_IN_TEMPLATES:
        return template
    return "step_by_step"


# What kind of recording this is. The template decides the document's
# structure; the session type tells the model what such a session's
# documentation must capture. "other" carries the user's own description.
SESSION_TYPES: dict[str, dict[str, str]] = {
    "demo": {
        "label": "Product demo / briefing",
        "focus": (
            "What the product is and the problem it solves, how it works (architecture, "
            "components, data flows), what was demonstrated step by step, differentiators, "
            "limitations, licensing or pricing if discussed, and agreed follow-ups."
        ),
    },
    "install": {
        "label": "Installation & setup",
        "focus": (
            "Prerequisites, the exact ordered steps, commands and configuration values, "
            "verification checks, errors hit and how they were fixed, and post-install tasks."
        ),
    },
    "engagement": {
        "label": "Customer engagement",
        "focus": (
            "The customer's context and goals, requirements and pain points raised, what was "
            "proposed or shown, objections and answers, decisions, commitments with owners, "
            "and next steps."
        ),
    },
    "training": {
        "label": "Training session",
        "focus": (
            "Learning objectives, concepts in teaching order, worked examples and exercises, "
            "tips and common mistakes, and a recap a learner can revisit."
        ),
    },
    "kt": {
        "label": "Knowledge transfer (KT)",
        "focus": (
            "Everything a new owner needs to take over: the system's purpose and context, "
            "architecture and components, environments, repositories and access, day-to-day "
            "operations and runbooks, known issues and workarounds, contacts, and open items."
        ),
    },
    "troubleshooting": {
        "label": "Troubleshooting / incident",
        "focus": (
            "Symptoms and impact, the timeline, diagnostic steps tried and their results, the "
            "root cause, the fix and how it was verified, and how to prevent or handle a recurrence."
        ),
    },
    "architecture": {
        "label": "Architecture / design review",
        "focus": (
            "Context and requirements, the proposed design and its components, data and "
            "control flows, alternatives and trade-offs, decisions with their rationale, "
            "risks, and open questions."
        ),
    },
    "meeting": {
        "label": "Meeting / status update",
        "focus": (
            "The meeting's purpose, topics discussed, decisions made, action items with owners "
            "and dates, risks and blockers, and open questions."
        ),
    },
    "process": {
        "label": "Process walkthrough",
        "focus": (
            "The end-to-end process as a repeatable procedure: roles, inputs, ordered steps, "
            "decision points, systems used, outputs, and how exceptions are handled."
        ),
    },
}
OTHER_SESSION_TYPE = "other"

DETAIL_LEVELS: dict[str, dict[str, str]] = {
    "concise": {
        "label": "Concise",
        "summary": "Only the important things: key concepts, decisions, essential steps and warnings.",
        "planning": (
            "Plan a short document: fewer, tighter sections that hold only what a reader must "
            "know (key concepts, decisions, essential steps, commands and settings, warnings, "
            "outcomes). Merge minor topics and leave out small talk, tangents, repetition and "
            "nice-to-know detail. Propose screenshots only for the screens a reader truly needs, "
            "usually one or two per section."
        ),
        "writing": (
            "Write concisely: short paragraphs and bullet points, one idea per bullet, no "
            "restating. Keep every essential command, setting, warning, decision and outcome; "
            "omit background, anecdotes and secondary detail."
        ),
    },
    "standard": {
        "label": "Standard",
        "summary": "Every main topic with enough explanation to understand and act on it.",
        "planning": (
            "Plan balanced coverage: a section for each main topic with enough explanation to "
            "understand and act on it. Leave out small talk and repetition."
        ),
        "writing": (
            "Write with balanced depth: explain each main point clearly enough to act on, "
            "without padding or repetition."
        ),
    },
    "detailed": {
        "label": "Detailed",
        "summary": "Comprehensive: every step, setting, example, caveat and answered question.",
        "planning": (
            "Plan a comprehensive document: a section for each topic discussed, capturing every "
            "step, setting, explanation, example, caveat, and question with its answer. Propose "
            "a screenshot for every distinct screen that supports the content."
        ),
        "writing": (
            "Write thoroughly: explain the why as well as the how, and include examples, edge "
            "cases, caveats, exact values and the answers given to questions. Completeness "
            "matters more than brevity, but never pad or repeat."
        ),
    },
}
DEFAULT_DETAIL_LEVEL = "standard"


def normalize_detail_level(value: str | None) -> str:
    key = (value or "").strip().lower()
    return key if key in DETAIL_LEVELS else DEFAULT_DETAIL_LEVEL


def normalize_session_type(value: str | None) -> str | None:
    key = (value or "").strip().lower()
    if key in SESSION_TYPES or key == OTHER_SESSION_TYPE:
        return key
    return None


def describe_session(session_type: str | None, custom_label: str | None) -> tuple[str | None, str | None]:
    """(label, focus) the models see for a job's session type.

    A built-in type has a fixed label and focus. "Other" uses the user's own
    words as the label with no focus, so the model infers what that kind of
    session's documentation needs.
    """

    key = normalize_session_type(session_type)
    custom = (custom_label or "").strip()[:200] or None
    if key in SESSION_TYPES:
        return SESSION_TYPES[key]["label"], SESSION_TYPES[key]["focus"]
    if key == OTHER_SESSION_TYPE:
        return custom, None
    return None, None
