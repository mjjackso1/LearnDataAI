import hashlib

import streamlit as st

import course_materials
from coaching_chatbot import ASSIGNMENT_TYPES, MODES, coach
from code_workspace import render_workspace
from media import (chart_input, course_image_context, course_image_input, create_illustration,
                   explain_attachment, explain_course_files, listen_button, show_illustration,
                   voice_input)
from review_chatbot import (DEFAULT_RUBRIC, analyze_evidence, evaluate_interpretation,
                          evidence_to_text)

# UI owner: Mera Singh. Backend integration points are marked below.

st.set_page_config(page_title="LearnDataAI", layout="wide")
course_materials.warm_up()  # start indexing the course materials in the background

# Colors, radius, and the dark theme live in .streamlit/config.toml.
# This CSS only adds what the theme cannot: typography and metric cards.
st.markdown("""
<style>
h1, h2, h3 {letter-spacing: -0.035em; font-weight: 600;}
h1 {font-size: 2.2rem !important;}
[data-testid="stMetric"] {background: #151b23; border: 1px solid #30363d; padding: 16px;}
.small-label {color: #8b949e; font-size: 0.82rem; letter-spacing: .08em; text-transform: uppercase;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("LearnDataAI")
    st.caption("DATA SCIENCE LEARNING PLATFORM")
    st.divider()
    page = st.radio(
        "Workspace",
        ["Overview", "Review Chatbot", "Coaching Chatbot", "Code Workspace", "Course Materials"],
        label_visibility="collapsed",
    )
    st.divider()

if page == "Overview":
    st.markdown('<p class="small-label">Workspace / Overview</p>', unsafe_allow_html=True)
    st.title("Understand your data.")
    st.write("Review visualizations, practice interpretations, and work through R concepts in one place.")
    st.divider()
    a, b, c = st.columns(3)
    a.metric("Chatbots", "02")
    b.metric("Workspace", "R + Python")
    c.metric("Status", "Prototype")
    st.subheader("Start here")
    st.write("**Review Chatbot** — Submit a chart and your interpretation for evidence-based review.")
    st.write("**Coaching Chatbot** — Ask questions and receive guided hints.")
    st.write("**Code Workspace** — Run R and Python in notebook cells, with AI help for errors.")
    st.write("**Course Materials** — Add your own notes and files for the coach, and get course images explained.")

# Mack Jackson and Latonya Smith: review_chatbot.py (evidence analysis and interpretation review).
elif page == "Review Chatbot":
    st.markdown('<p class="small-label">Workspace / Review</p>', unsafe_allow_html=True)
    st.title("Review Chatbot")
    st.caption("Submit a chart or R output and explain what you think it shows.")
    left, right = st.columns([1, 1], gap="large")
    with left:
        file = st.file_uploader("Chart or R output", type=["png", "jpg", "jpeg", "pdf"])
        if file and file.type.startswith("image/"):
            st.image(file, caption=file.name, width="stretch")
        elif file:
            st.caption(f"Selected: {file.name}")
    with right:
        assignment = st.selectbox("Assignment type", ["Practice", "Graded work"])
        voice_input("review_interpretation", label="Record your interpretation")
        interpretation = st.text_area("Your interpretation", height=190, key="review_interpretation",
                                      placeholder="Describe the pattern, labels, and evidence...")
        if st.button("Submit for review", type="primary", width="stretch"):
            if not file or not interpretation.strip():
                st.warning("Add a chart and an interpretation first.")
            else:
                # Mack: evidence analysis. Reuse the result if the same file is resubmitted.
                file_bytes = file.getvalue()
                file_key = hashlib.sha256(file_bytes).hexdigest()
                cached = st.session_state.get("review_evidence")
                if not cached or cached.get("file_key") != file_key or cached["status"] != "ok":
                    with st.spinner("Analyzing chart evidence..."):
                        cached = analyze_evidence(file_bytes, file.name, file.type)
                        cached["file_key"] = file_key
                    st.session_state["review_evidence"] = cached
                # Latonya: interpretation evaluation against the evidence and rubric.
                if cached["status"] == "ok":
                    with st.spinner("Reviewing your interpretation..."):
                        # RAG: course excerpts related to the interpretation and the chart
                        hits = course_materials.retrieve(
                            f"{interpretation}\n{cached['evidence'].get('summary') or ''}")
                        review = evaluate_interpretation(
                            cached, interpretation, DEFAULT_RUBRIC, assignment,
                            course_context=course_materials.as_course_context(hits) or None)
                    review["file_key"], review["assignment"] = file_key, assignment
                    review["sources"] = hits
                    st.session_state["review_evaluation"] = review

    # Mack: show the extracted evidence for the current upload.
    result = st.session_state.get("review_evidence")
    if file and result and result.get("file_key") == hashlib.sha256(file.getvalue()).hexdigest():
        st.divider()
        st.subheader("Evidence")
        if result["status"] != "ok":
            st.error(result["error"])
        else:
            ev = result["evidence"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Content", ev["content_type"].replace("_", " ").title())
            m2.metric("Chart type", (ev["chart_type"] or "None").title())
            m3.metric("Confidence", ev["overall_confidence"].title())
            st.write(ev["summary"])
            issues = [f"**{q['type'].replace('_', ' ')}**: {q['description']}" for q in ev["quality_issues"]]
            issues += [f"**unreadable**: {item}" for item in ev["unreadable_elements"]]
            if issues:
                st.warning("Some details could not be confirmed from the file:\n\n- " + "\n- ".join(issues))
            with st.expander("Extracted details"):
                st.code(evidence_to_text(result), language="text")
            with st.expander("Structured evidence (JSON)"):
                st.json({k: v for k, v in result.items() if k != "file_key"})

        # Latonya: show the interpretation review for the current upload.
        review = st.session_state.get("review_evaluation")
        if review and review.get("file_key") == result.get("file_key"):
            st.divider()
            st.subheader("Interpretation review")
            if review["status"] != "ok":
                st.error(review["error"])
            else:
                rv = review["evaluation"]
                st.metric("Review confidence", rv["confidence"].title())
                st.write(rv["feedback"])
                listen_button(rv["feedback"], key="review_feedback")
                course_materials.show_sources(review.get("sources"))

                verdict_labels = {"supported": "✅ Supported", "contradicted": "❌ Contradicted",
                                  "unverifiable": "❔ Cannot be verified",
                                  "not_in_evidence": "💭 Not shown in the file"}
                if rv["claims"]:
                    st.markdown("**Your claims**")
                    for claim in rv["claims"]:
                        st.markdown(f"- {verdict_labels[claim['verdict']]}: *{claim['claim']}*  \n"
                                    f"  {claim['reason']}")

                graded = review.get("assignment") == "Graded work"  # graded work gets hints, not answers
                if rv["misconceptions"]:
                    st.markdown("**Things to rethink**" if graded else "**Misconceptions and corrections**")
                    for item in rv["misconceptions"]:
                        st.warning(f"**{item['misconception']}**\n\n{item['correction']}")

                if rv["omissions"]:
                    st.markdown("**Look again at**" if graded else "**What you missed**")
                    for item in rv["omissions"]:
                        st.markdown(f"- **{item['what_was_missed']}**: {item['why_it_matters']}")

                if rv["rubric_scores"]:
                    with st.expander("Rubric"):
                        for score in rv["rubric_scores"]:
                            st.markdown(f"- **{score['criterion']}**: "
                                        f"{score['rating'].replace('_', ' ')}. {score['comment']}")

# Lakeitha Beal: coaching_chatbot.py. Jamie Sterling: media.py voice, attachments, audio, example charts.
elif page == "Coaching Chatbot":
    st.markdown('<p class="small-label">Workspace / Coaching</p>', unsafe_allow_html=True)
    st.title("Coaching Chatbot")
    st.caption("Ask about charts, interpretations, and introductory data science concepts.")
    # Jamie: voice input must be drawn before the text box it fills.
    voice_input("coach_question")
    question = st.text_area("Your question", placeholder="What does this scatterplot suggest?",
                            height=130, key="coach_question")
    c1, c2 = st.columns(2)
    mode = c1.selectbox("Response format", MODES)
    assignment = c2.selectbox("Assignment type", ASSIGNMENT_TYPES, key="coach_assignment")

    # Jamie: optional chart and course image for the coach to discuss.
    evidence = chart_input()
    course_image = course_image_input()
    review = st.session_state.get("review_evaluation")
    if not (evidence and review and review.get("file_key") == evidence.get("file_key")):
        review = None

    ask, explain = st.columns(2)
    if ask.button("Ask coach", type="primary", width="stretch"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("The coach is thinking..."):
                hits = course_materials.retrieve(question)  # RAG: course corpus + student uploads
                context = (([course_image_context(course_image)] if course_image else [])
                           + course_materials.as_course_context(hits))
                answer = coach(question, mode, assignment, evidence_result=evidence,
                               review_result=review, course_context=context or None,
                               history=st.session_state.get("coach_history"))
            answer["request"], answer["sources"] = question, hits
            if answer["status"] == "ok":  # remembered so follow-up questions make sense
                st.session_state.setdefault("coach_history", []).append(
                    {"question": question, "answer": answer["response"]})
            st.session_state["coach_answer"] = answer
            st.session_state.pop("coach_illustration", None)
    if explain.button("Explain my chart / course image", width="stretch",
                      disabled=not (evidence or course_image)):
        with st.spinner("The coach is explaining..."):
            answer = explain_attachment(evidence, course_image, assignment_type=assignment,
                                        review_result=review)
        st.session_state["coach_answer"] = answer
        st.session_state.pop("coach_illustration", None)

    answer = st.session_state.get("coach_answer")
    if answer:
        st.divider()
        if answer["status"] != "ok":
            st.error(answer["error"])
        else:
            st.caption(f"Response format: {answer['mode']}")
            st.markdown(answer["response"])
            listen_button(answer["response"], key="coach_answer")
            course_materials.show_sources(answer.get("sources"))
            if st.session_state.get("coach_history"):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.caption("The coach remembers your last few questions, so you can ask follow-ups.")
                    if st.button("Start over", key="coach_start_over"):
                        st.session_state.pop("coach_history", None)
                        st.session_state.pop("coach_answer", None)
                        st.session_state.pop("coach_illustration", None)
                        st.rerun()
            # Jamie: example chart, created once per answer.
            if "coach_illustration" not in st.session_state:
                with st.spinner("Drawing an example chart..."):
                    st.session_state["coach_illustration"] = create_illustration(
                        answer.get("request") or "", answer["response"], answer["mode"],
                        assignment, evidence_result=evidence)
            show_illustration(st.session_state["coach_illustration"])


# Corinthian Ewesuedo: Code Workspace (code_workspace.py; cells run in the browser via browser_runtime.py).
elif page == "Code Workspace":
    st.markdown('<p class="small-label">Workspace / Code</p>', unsafe_allow_html=True)
    st.title("Code Workspace")
    st.caption("A notebook for R and Python. Add cells, run them, and use the sidebar to "
               "generate a cell with AI or download the notebook as .ipynb.")
    render_workspace()

# Team: coordinate course retrieval (course_materials.py). Jamie Sterling: media.py image explanations.
elif page == "Course Materials":
    st.markdown('<p class="small-label">Workspace / Resources</p>', unsafe_allow_html=True)
    st.title("Course Materials")
    st.caption("Add your own files for the chatbots to use alongside the course materials.")
    course_materials.corpus_status_ui()
    source = st.radio("Material type", ["Personal notes", "Other files"], horizontal=True)
    files = st.file_uploader("Upload materials", type=["pdf", "txt", "docx", "pptx", "png", "jpg"],
                             accept_multiple_files=True)
    if files:
        # Jamie: explain course images; read images become available on the coach page.
        explain_course_files(files, source)
    course_materials.uploads_ui(files, source)  # indexes new files; lists them with Remove buttons
    if files:
        st.info("Your files are kept for this session only, and only you can search them.")
