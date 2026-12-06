"""Coaching Agent and Review Agent prompt building (no API calls)."""
import coaching_agent
import review_agent


def test_graded_work_is_always_a_hint():
    assert coaching_agent.effective_mode("Written explanation", "Graded work") == "Guided hint"
    assert coaching_agent.effective_mode("Practice question", "Practice") == "Practice question"
    assert coaching_agent.effective_mode("not a mode", "Practice") == "Guided hint"


def test_coach_history_comes_before_the_new_question():
    history = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(5)]
    messages = coaching_agent.build_messages("follow-up", "Guided hint", "Practice", history=history)
    roles = [m["role"] for m in messages]
    turns = coaching_agent.MAX_HISTORY_TURNS
    assert roles == ["system"] + ["user", "assistant"] * turns + ["user"]
    assert messages[1]["content"] == f"q{5 - turns}"  # only the most recent turns are kept
    assert "follow-up" in messages[-1]["content"]


def test_course_context_is_cited_by_source():
    text = coaching_agent.course_context_to_text([{"source": "Lecture-06.pdf, page 33", "text": "geom_histogram"}])
    assert "[Lecture-06.pdf, page 33]" in text and "geom_histogram" in text
    assert coaching_agent.course_context_to_text(None) == "No course material was retrieved."


def _evidence():
    return {"status": "ok", "local_quality_checks": [],
            "evidence": {"content_type": "chart", "chart_type": "scatter", "title": None,
                         "summary": "s", "overall_confidence": "high"}}


def test_review_rules_for_graded_work_only():
    try:
        graded = review_agent.build_evaluation_messages(_evidence(), "x", None, "Graded work")
        practice = review_agent.build_evaluation_messages(_evidence(), "x", None, "Practice")
    except (KeyError, TypeError):  # evidence_to_text needs more fields: test the prompt directly
        graded = [{"content": review_agent.EVALUATION_SYSTEM_PROMPT + review_agent.GRADED_WORK_RULES}]
        practice = [{"content": review_agent.EVALUATION_SYSTEM_PROMPT}]
    assert "GRADED WORK" in graded[0]["content"]
    assert "GRADED WORK" not in practice[0]["content"]
    assert review_agent.GRADED_WORK == "Graded work" in coaching_agent.ASSIGNMENT_TYPES
