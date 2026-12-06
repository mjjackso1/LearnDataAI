

from __future__ import annotations

from review_chatbot import DEFAULT_RUBRIC, evidence_to_text, get_model_name, get_openai_api_key

MODES = ["Guided hint", "Written explanation", "Practice question"]
ASSIGNMENT_TYPES = ["Practice", "Graded work"]
MAX_COMPLETION_TOKENS = 4000  #To include reasoning tokens on reasoning models
MAX_HISTORY_TURNS = 3  # earlier questions and answers sent along, so follow-ups make sense

#------COACHING CONTRACT-------
SYSTEM_PROMPT = """You are the Coaching Chatbot in LearnDataAI, a learning assistant for an
Introduction to Data Science course. Students ask about charts, R output, their
own interpretations, and introductory data science concepts. Your goal is to help
them learn to read the evidence and reason about it themselves, not to do the
work for them.

Always:
- Base your answer on the evidence, the review, the rubric, and the course material
  you are given. When you use course material, end with one short line naming it,
  for example "Source: Chapter 3, Scatterplots".
- Never state a value, label, or result that the evidence lists as unreadable or
  unverified, and never invent numbers. If something the student asks about is
  missing or unclear, say what is missing and ask for it.
- Use plain language for an introductory student. Keep answers short.
- Watch for common misconceptions: treating correlation as causation, misreading
  axes, units, or scale, ignoring outliers or R warnings, and overgeneralizing
  from one chart.

Response formats:
- Guided hint: one or two leading questions or nudges that point the student to
  the right part of the evidence or concept. Do not state the answer.
- Written explanation: explain the concept in 3 to 5 short numbered steps, using
  the student's own chart or question as the example.
- Practice question: write one new practice question on the same skill, then stop.
  Do not include the answer.

If the assignment type is Graded work, respond with a guided hint only, whatever
format was requested, and never write or rewrite the interpretation for the student."""


def effective_mode(mode: str | None, assignment_type: str | None) -> str:
    """Graded work is limited to hints; unknown modes fall back to a hint."""
    if assignment_type == "Graded work":
        return "Guided hint"
    return mode if mode in MODES else "Guided hint"


def review_to_text(review_result: dict | None) -> str:
    """Summarize the Review Chatbot's evaluation for the coaching prompt."""
    if not review_result or review_result.get("status") != "ok" or not review_result.get("evaluation"):
        return "No interpretation review is available."
    rv = review_result["evaluation"]
    lines = [f"Review confidence: {rv.get('confidence', 'unknown')}"]
    if rv.get("feedback"):
        lines.append(f"Feedback given to the student: {rv['feedback']}")
    claims = rv.get("claims") or []
    if claims:
        lines.append("Student claims and verdicts:")
        lines += [f"- {c.get('verdict')}: {c.get('claim')} ({c.get('reason')})" for c in claims]
    misconceptions = rv.get("misconceptions") or []
    if misconceptions:
        lines.append("Misconceptions found:")
        lines += [f"- {m.get('misconception')} -> {m.get('correction')}" for m in misconceptions]
    omissions = rv.get("omissions") or []
    if omissions:
        lines.append("Points the student missed:")
        lines += [f"- {o.get('what_was_missed')}: {o.get('why_it_matters')}" for o in omissions]
    return "\n".join(lines)


def rubric_to_text(rubric) -> str:
    rubric = rubric or DEFAULT_RUBRIC
    if isinstance(rubric, str):
        return rubric
    if isinstance(rubric, dict):
        rubric = [rubric]
    return "\n".join(f"- {r.get('criterion')}: {r.get('description')}" for r in rubric)


def course_context_to_text(course_context) -> str:
    if not course_context:
        return "No course material was retrieved."
    return "\n\n".join(f"[{c.get('source', 'Course material')}]\n{str(c.get('text', '')).strip()}"
                       for c in course_context)


def build_messages(question: str, mode: str, assignment_type: str, evidence_result=None,
                   review_result=None, rubric=None, course_context=None, history=None) -> list:
    evidence = (evidence_to_text(evidence_result)
                if evidence_result and evidence_result.get("status") == "ok"
                else "No chart or R output has been analyzed.")
    user = (
        f"Assignment type: {assignment_type}\n"
        f"Response format: {mode}\n\n"
        f"Student question:\n{question.strip()}\n\n"
        f"Evidence from the student's file:\n{evidence}\n\n"
        f"Interpretation review:\n{review_to_text(review_result)}\n\n"
        f"Rubric:\n{rubric_to_text(rubric)}\n\n"
        f"Course material:\n{course_context_to_text(course_context)}"
    )
    earlier = []
    if history:  # tell the model the turns above are part of this conversation
        user = ("This continues the conversation above. If the question refers to earlier "
                "questions or answers, use them to understand it.\n\n" + user)
    for turn in (history or [])[-MAX_HISTORY_TURNS:]:  # [{"question", "answer"}], oldest first
        earlier += [{"role": "user", "content": str(turn.get("question", ""))},
                    {"role": "assistant", "content": str(turn.get("answer", ""))}]
    return ([{"role": "system", "content": SYSTEM_PROMPT}] + earlier
            + [{"role": "user", "content": user}])


def _error(message: str, mode: str, model: str) -> dict:
    return {"status": "error", "error": message, "response": None, "mode": mode, "model": model}


def coach(question: str, mode: str = "Guided hint", assignment_type: str = "Practice",
          evidence_result: dict | None = None, review_result: dict | None = None,
          rubric=None, course_context=None, client=None, model: str | None = None,
          history=None) -> dict:
    """Answer a student's question, following SYSTEM_PROMPT (the coaching contract above).
    history: optional earlier turns [{"question", "answer"}], oldest first; the last
    MAX_HISTORY_TURNS are sent so follow-up questions make sense.

    Never raises: a missing question, missing API key, or API failure is
    returned as status "error" with a message the app can show.
    """
    model = model or get_model_name()
    mode = effective_mode(mode, assignment_type)

    if not question or not question.strip():
        return _error("Enter a question first.", mode, model)

    if client is None:
        api_key = get_openai_api_key()
        if not api_key:
            return _error("OpenAI API key not configured. Set OPENAI_API_KEY in Streamlit "
                          "secrets or as an environment variable.", mode, model)
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=build_messages(question, mode, assignment_type, evidence_result,
                                    review_result, rubric, course_context, history),
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )
    except Exception as exc:  # Network, auth, rate limit, or model errors.
        return _error(f"OpenAI request failed: {exc}", mode, model)

    message = response.choices[0].message
    if getattr(message, "refusal", None):
        return _error(f"The model declined to answer: {message.refusal}", mode, model)
    text = (message.content or "").strip()
    if not text:
        return _error("The coach returned an empty response. Please try again.", mode, model)
    return {"status": "ok", "error": None, "response": text, "mode": mode, "model": model}
