"""Course materials: chunking, reading uploads, and corpus errors (no API calls)."""
import io

import course_materials as cm


def test_chunks_stay_near_the_size_limit():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    chunks = cm._chunks(text, size=500)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    assert "Paragraph 0." in chunks[0] and "Paragraph 19." in chunks[-1]


def test_one_long_paragraph_is_split():
    assert all(len(c) <= 100 for c in cm._chunks("x" * 950, size=100))


def test_extract_text_from_each_upload_type():
    import docx
    import pptx
    import pymupdf

    document = docx.Document(); document.add_paragraph("docx words")
    buf = io.BytesIO(); document.save(buf)
    assert "docx words" in cm.extract_text("notes.docx", buf.getvalue())[0][1]

    deck = pptx.Presentation(); slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "pptx words"
    buf = io.BytesIO(); deck.save(buf)
    location, text = cm.extract_text("slides.pptx", buf.getvalue())[0]
    assert location == "slide 1" and "pptx words" in text

    pdf = pymupdf.open(); pdf.new_page().insert_text((72, 72), "pdf words")
    sections = cm.extract_text("handout.pdf", pdf.tobytes())
    assert sections[0][0] == "page 1" and "pdf words" in sections[0][1]

    assert cm.extract_text("plain.txt", b"text words") == [("", "text words")]
    assert cm.extract_text("photo.png", b"\x89PNG") == []


def test_corpus_errors_are_reported(monkeypatch):
    monkeypatch.setattr(cm, "_corpus_key", lambda: None)
    assert cm.load_corpus()["error"] == "COURSE_CORPUS_KEY is not set in Streamlit secrets."
    from cryptography.fernet import Fernet
    monkeypatch.setattr(cm, "_corpus_key", lambda: Fernet.generate_key().decode())
    assert "does not decrypt" in cm.load_corpus()["error"]


def test_a_failed_index_is_retried_later(monkeypatch):
    calls = []

    def failing_build():
        calls.append(1)
        raise RuntimeError("OpenAI is down")

    monkeypatch.setattr(cm, "_build_index", failing_build)
    monkeypatch.setattr(cm, "_state", {"index": None, "failure": None, "failed_at": 0.0, "warming": None})
    assert cm._index()["error"] == "OpenAI is down"
    assert cm._index()["status"] == "error" and len(calls) == 1  # not retried within RETRY_SECONDS
    cm._state["failed_at"] -= cm.RETRY_SECONDS + 1
    cm._index()
    assert len(calls) == 2  # retried after RETRY_SECONDS
