# Shared integration: coordinate with review and coaching agent owners.
# Retrieves approved course materials with ChromaDB (RAG) for the agents.
"""Course corpus retrieval (RAG) with ChromaDB.

The course materials (lectures, homework, labs, worked examples, syllabus, grading
criteria, final project) are in course_corpus.jsonl.enc, encrypted with Fernet
because they are the instructor's copyrighted materials. The key is the
COURSE_CORPUS_KEY Streamlit secret.

At first use the app decrypts the file in memory, embeds every excerpt with OpenAI
(text-embedding-3-small), and indexes them in an in-memory ChromaDB collection,
once per server process. Nothing decrypted is written to disk.

Each record in the corpus: {"id", "source", "topic", "text"}, already split into
excerpts (median ~300 characters).

Students can also add their own files (Course Materials page). Their text is split
into excerpts and indexed in a separate ChromaDB collection for that browser session
only, so no other student can retrieve it. retrieve() searches both and labels the
student's excerpts with the material type they chose ("Personal notes: file.pdf").

Main functions:
    corpus_status()            -> {"status": "ok"|"error", "error", "excerpts", "files"}
    retrieve(query, k, topic)  -> list of {"id", "source", "topic", "text", "distance"}
    as_course_context(hits)    -> the list coach(course_context=...) expects
    add_uploads(files, label)  -> index the student's uploaded files for this session
UI helpers used by app.py: corpus_search_ui(), uploads_ui(files, label), show_sources(hits).
All of them never raise: problems come back as status "error" or an empty list.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import uuid

import streamlit as st

from review_agent import get_openai_api_key

CORPUS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "course_corpus.jsonl.enc")
KEY_NAME = "COURSE_CORPUS_KEY"
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION = "course_corpus"
DEFAULT_K = 4
MAX_DISTANCE = 0.65  # cosine distance; farther excerpts are not related enough to cite
MIN_CHARS = 80       # shorter excerpts (slide titles such as "An Example in R") are not cited
UPLOAD_CHUNK_CHARS = 900
MAX_UPLOAD_EXCERPTS = 300  # per file, to bound embedding time and cost
UPLOADS_KEY = "course_uploads"  # session state: {"collection": name, "files": {hash: {...}}}
EMBED_BATCH = 200


def _corpus_key() -> str | None:
    """COURSE_CORPUS_KEY from the environment, then Streamlit secrets."""
    key = os.environ.get(KEY_NAME)
    if not key:
        try:
            key = st.secrets.get(KEY_NAME)
        except Exception:  # no secrets file
            key = None
    return key or None


def _file_name(source: str) -> str:
    """'Lecture-03.pdf, page 5' -> 'Lecture-03.pdf'; 'HW(1).Rmd, excerpt 2' -> 'HW(1).Rmd'."""
    return re.sub(r", (page|excerpt) \d+$", "", source)


def load_corpus() -> dict:
    """Decrypt and parse the corpus. Output: {"status", "error", "records"}."""
    if not os.path.exists(CORPUS_PATH):
        return {"status": "error", "error": "The course corpus file (course_corpus.jsonl.enc) is missing.",
                "records": []}
    key = _corpus_key()
    if not key:
        return {"status": "error", "error": f"{KEY_NAME} is not set in Streamlit secrets.", "records": []}
    try:
        from cryptography.fernet import Fernet, InvalidToken
    except ImportError:
        return {"status": "error", "error": "The cryptography package is not installed.", "records": []}
    try:
        with open(CORPUS_PATH, "rb") as f:
            plain = Fernet(key.encode()).decrypt(f.read()).decode("utf-8")
    except (InvalidToken, ValueError):
        return {"status": "error", "error": f"{KEY_NAME} does not decrypt the course corpus.", "records": []}
    records = []
    for line in plain.splitlines():
        if line.strip():
            record = json.loads(line)
            if str(record.get("text", "")).strip():
                records.append(record)
    return {"status": "ok", "error": None, "records": records}


@st.cache_resource(show_spinner="Loading course materials (first use only)...")
def _index() -> dict:
    """Decrypt, embed, and index the corpus once per server process."""
    loaded = load_corpus()
    if loaded["status"] != "ok":
        return {**loaded, "collection": None, "client": None}
    api_key = get_openai_api_key()
    if not api_key:
        return {"status": "error", "error": "OpenAI API key not configured.", "records": [],
                "collection": None, "client": None}
    try:
        import chromadb
        from chromadb.config import Settings
        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

        client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
        embed = OpenAIEmbeddingFunction(api_key=api_key, model_name=EMBEDDING_MODEL)
        collection = client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=embed)
        records = loaded["records"]
        for start in range(0, len(records), EMBED_BATCH):
            batch = records[start:start + EMBED_BATCH]
            collection.upsert(
                ids=[r["id"] for r in batch],
                documents=[r["text"] for r in batch],
                metadatas=[{"source": r["source"], "topic": r.get("topic", ""),
                            "file": _file_name(r["source"])} for r in batch])
    except Exception as exc:
        return {"status": "error", "error": f"Could not index the course materials: {exc}",
                "records": [], "collection": None, "client": None}
    return {"status": "ok", "error": None, "records": records, "collection": collection,
            "client": client, "embed": embed}


def corpus_status() -> dict:
    """Whether the course materials are ready, and how many excerpts and files they have."""
    index = _index()
    files = {_file_name(r["source"]) for r in index["records"]}
    return {"status": index["status"], "error": index["error"],
            "excerpts": len(index["records"]), "files": len(files)}


def topics() -> list:
    """The corpus topics (e.g. "lecture", "homework 03"), for filters."""
    return sorted({r.get("topic", "") for r in _index()["records"] if r.get("topic")})


def _query(collection, query, k, where=None):
    result = collection.query(query_texts=[query], n_results=k, where=where)
    return [{"id": i, "source": m["source"], "topic": m.get("topic", ""), "text": t,
             "distance": round(float(d), 3)}
            for i, t, m, d in zip(result["ids"][0], result["documents"][0],
                                  result["metadatas"][0], result["distances"][0])]


def retrieve(query: str, k: int = DEFAULT_K, topic: str | None = None,
             max_distance: float = MAX_DISTANCE, include_uploads: bool = True) -> list:
    """The k excerpts closest to the query, from the course corpus and (unless topic is
    given) the student's uploads this session. Excerpts farther than max_distance or
    shorter than MIN_CHARS are left out.
    Output: [{"id", "source", "topic", "text", "distance"}], best first; [] when nothing
    is available or related."""
    if not query or not query.strip():
        return []
    query = query.strip()[:8000]
    index, hits = _index(), []
    try:
        if index["status"] == "ok":
            hits += _query(index["collection"], query, k * 3, {"topic": topic} if topic else None)
        uploads = _uploads_collection(create=False)
        if include_uploads and not topic and uploads is not None and uploads.count():
            hits += _query(uploads, query, min(k * 3, uploads.count()))
    except Exception:
        return []
    hits = [h for h in hits if h["distance"] <= max_distance and len(h["text"].strip()) >= MIN_CHARS]
    return sorted(hits, key=lambda h: h["distance"])[:k]


def as_course_context(hits: list) -> list:
    """Retrieved excerpts in the form coach(course_context=...) expects."""
    return [{"source": h["source"], "text": h["text"]} for h in hits]


# ---------------------------------------------------------------------------
# Student uploads: indexed for this session only.
# ---------------------------------------------------------------------------
def _uploads_state() -> dict:
    return st.session_state.setdefault(UPLOADS_KEY, {"collection": f"uploads_{uuid.uuid4().hex}",
                                                     "files": {}})


def _uploads_collection(create: bool = True):
    """This session's ChromaDB collection of uploaded excerpts (None if not available)."""
    index = _index()
    if index.get("client") is None:
        return None
    state = _uploads_state()
    if not create and not state["files"]:
        return None
    return index["client"].get_or_create_collection(
        state["collection"], metadata={"hnsw:space": "cosine"}, embedding_function=index["embed"])


def _chunks(text: str, size: int = UPLOAD_CHUNK_CHARS) -> list:
    """Split text into excerpts of about `size` characters on paragraph or line breaks."""
    pieces, current = [], ""
    for block in re.split(r"\n\s*\n|\n", text):
        block = block.strip()
        if not block:
            continue
        while len(block) > size:  # one very long paragraph
            pieces.append(block[:size])
            block = block[size:]
        if current and len(current) + len(block) + 1 > size:
            pieces.append(current)
            current = block
        else:
            current = f"{current}\n{block}" if current else block
    if current:
        pieces.append(current)
    return pieces


def extract_text(name: str, data: bytes) -> list:
    """Text of an uploaded file as [(location, text)], e.g. [("page 2", "...")].
    Supports PDF, Word, PowerPoint, and plain-text files (txt, md, R, Rmd)."""
    extension = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if extension == "pdf":
        import pymupdf
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return [(f"page {i + 1}", page.get_text()) for i, page in enumerate(doc)]
    if extension == "docx":
        import io
        import docx
        document = docx.Document(io.BytesIO(data))
        return [("", "\n".join(p.text for p in document.paragraphs))]
    if extension == "pptx":
        import io
        import pptx
        deck = pptx.Presentation(io.BytesIO(data))
        return [(f"slide {i + 1}", "\n".join(shape.text_frame.text for shape in slide.shapes
                                              if shape.has_text_frame))
                for i, slide in enumerate(deck.slides)]
    if extension in ("txt", "md", "r", "rmd"):
        return [("", data.decode("utf-8", errors="replace"))]
    return []  # images are explained by media.py instead


def add_uploads(files, label: str) -> list:
    """Index the student's uploaded files for this session (each file once).
    Input: the list from st.file_uploader and the material type, e.g. "Personal notes".
    Output: [{"name", "status": "ok"|"error"|"skipped", "excerpts", "error"}]."""
    state, results = _uploads_state(), []
    for upload in files or []:
        name, data = upload.name or "file", upload.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        if digest in state["files"]:
            results.append(state["files"][digest])
            continue
        try:
            sections = extract_text(name, data)
        except Exception as exc:
            results.append({"name": name, "status": "error", "excerpts": 0,
                            "error": f"Could not read {name}: {exc}"})
            continue
        if not sections:
            results.append({"name": name, "status": "skipped", "excerpts": 0, "error": None})
            continue
        ids, docs, metas = [], [], []
        for location, text in sections:
            for n, chunk in enumerate(_chunks(text), start=1):
                where = location or f"excerpt {n}"
                if location and len(_chunks(text)) > 1:
                    where = f"{location}, excerpt {n}"
                ids.append(f"{digest[:16]}:{len(ids)}")
                docs.append(chunk)
                metas.append({"source": f"{label}: {name}, {where}", "topic": "student upload"})
        ids, docs, metas = ids[:MAX_UPLOAD_EXCERPTS], docs[:MAX_UPLOAD_EXCERPTS], metas[:MAX_UPLOAD_EXCERPTS]
        if not docs:
            entry = {"name": name, "status": "error", "excerpts": 0,
                     "error": f"No text was found in {name}."}
        else:
            try:
                collection = _uploads_collection()
                if collection is None:
                    raise RuntimeError(corpus_status()["error"] or "search is unavailable")
                collection.upsert(ids=ids, documents=docs, metadatas=metas)
                entry = {"name": name, "status": "ok", "excerpts": len(docs), "error": None}
            except Exception as exc:
                results.append({"name": name, "status": "error", "excerpts": 0,
                                "error": f"Could not add {name}: {exc}"})
                continue
        state["files"][digest] = entry
        results.append(entry)
    return results


# ---------------------------------------------------------------------------
# UI helpers for app.py
# ---------------------------------------------------------------------------
def corpus_search_ui() -> None:
    """Course corpus status and a search box (Course Materials page)."""
    status = corpus_status()
    if status["status"] != "ok":
        st.warning(f"Course materials are unavailable: {status['error']}")
        return
    st.caption(f"Course materials loaded: {status['excerpts']} excerpts from {status['files']} course "
               "files (lectures, homework, labs, worked examples, syllabus, and final project). "
               "The Coaching Agent uses them, plus anything you add below, to answer your questions.")
    left, right = st.columns([3, 1])
    query = left.text_input("Search course materials", key="corpus_search",
                            placeholder="e.g. how to make a histogram with ggplot")
    topic = right.selectbox("Topic", ["All"] + topics(), key="corpus_topic")
    if query.strip():
        hits = retrieve(query, k=5, topic=None if topic == "All" else topic)
        if not hits:
            st.info("No closely related course material was found.")
        for hit in hits:
            with st.expander(hit["source"]):
                st.text(hit["text"])


def uploads_ui(files, label: str) -> None:
    """Index uploaded files and report what was added (Course Materials page)."""
    for entry in add_uploads(files, label):
        if entry["status"] == "ok":
            st.caption(f"Added to your materials: {entry['name']} ({entry['excerpts']} excerpts)")
        elif entry["status"] == "error":
            st.warning(entry["error"])


def show_sources(hits) -> None:
    """List the course excerpts an answer was based on (Coaching Agent page)."""
    if hits:
        with st.expander(f"Course materials used ({len(hits)})"):
            for hit in hits:
                st.markdown(f"**{hit['source']}**")
                st.text(hit["text"][:600])
