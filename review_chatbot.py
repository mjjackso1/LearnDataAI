"""Review Chatbot backend for LearnDataAI.

Owners: Mack Jackson and Latonya Smith

The Review Chatbot has two halves:

  PART 1 - EVIDENCE ANALYSIS (Mack Jackson)        <- implemented in this file
      Reads an uploaded chart, graph, or R output (PNG, JPG, JPEG, or PDF),
      sends it to the OpenAI multimodal API, and returns a structured
      "evidence" dictionary describing only what is visible in the file.

  PART 2 - INTERPRETATION EVALUATION (Latonya Smith)  <- implemented in this file
      Compares the student's interpretation against the evidence and the
      instructor rubric, labels each claim, identifies misconceptions, and
      returns structured feedback with corrective explanations.

Public entry point for Part 1:

    analyze_evidence(file_bytes, filename, mime_type=None,
                     client=None, model=None) -> dict

Public entry point for Part 2:

    evaluate_interpretation(result, interpretation, rubric=None,
                            assignment_type=None, client=None, model=None) -> dict

See EVIDENCE CONTRACT below for the exact shape of the returned dictionary.

API key: read from the OPENAI_API_KEY environment variable or Streamlit
secrets (.streamlit/secrets.toml locally, the app's Secrets settings on
Streamlit Community Cloud). The key is never stored in this file.
Optional: OPENAI_MODEL overrides the default vision model.
"""

from __future__ import annotations

import base64
import io
import json
import os

from PIL import Image, ImageFilter, ImageOps, ImageStat

# =============================================================================
# PART 1 - EVIDENCE ANALYSIS (Mack Jackson)
# =============================================================================

DEFAULT_MODEL = "gpt-5.4-mini"
SUPPORTED_EXTENSIONS = {"png", "jpg", "jpeg", "pdf"}

MAX_PDF_PAGES = 5          # Only the first pages of long PDFs are analyzed.
PDF_RENDER_ZOOM = 2.0      # 2.0 = about 144 DPI, enough for axis tick labels.
MAX_IMAGE_SIDE = 2048      # Larger images are downscaled before upload.
MIN_READABLE_SIDE = 300    # Below this, small text is usually unreadable.
BLUR_THRESHOLD = 600.0     # Edge-strength score below this suggests blur.

# -----------------------------------------------------------------------------
# EVIDENCE CONTRACT (what analyze_evidence returns)
#
# Latonya: this is the dictionary your evaluation functions receive. Every
# top-level key is always present, on success and on error. Inside "evidence",
# lists may be empty and fields marked "| None" are None when something is not
# shown or cannot be read; the model is instructed never to guess.
#
# {
#   "status": "ok" | "error",
#   "error": str | None,               # message when status == "error"
#   "source": {
#       "filename": str,
#       "file_kind": "image" | "pdf" | None,   # None on error
#       "pages_analyzed": int,          # 1 for images, up to MAX_PDF_PAGES
#                                       # for PDFs, 0 on error
#       "pdf_text": str | None,         # embedded PDF text (useful for R output);
#                                       # None for images and scanned PDFs
#   },
#   "local_quality_checks": [           # computed without the API (Pillow);
#                                       # empty list on error
#       {"page": int, "width": int, "height": int,
#        "sharpness_score": float,
#        "flags": [str, ...]}           # "low_resolution", "possibly_blurry"
#   ],
#   "evidence": {                       # produced by the model; enforced by
#                                       # EVIDENCE_SCHEMA below
#       "content_type": "chart" | "r_output" | "chart_and_r_output" | "other" | "unreadable",
#       "chart_type": str | None,       # e.g. "scatterplot", "histogram"
#       "title": str | None,
#       "axes": [{"axis", "label", "units", "scale", "range"}],
#       "legend": [{"label", "meaning"}],
#       "variables": [str],
#       "trends": [str],                # patterns and relationships
#       "statistical_values": [{"name", "value", "location"}],  # copied verbatim
#       "outliers": [str],
#       "r_output": {"code": [str], "results": [str], "warnings": [str], "errors": [str]},
#       "quality_issues": [{"type", "description"}],
#       "unreadable_elements": [str],
#       "overall_confidence": "high" | "medium" | "low",  # forced to "low" when
#                                       # the local check flags blur or low resolution.
#   On blurry files, title, axis label/units/range, and statistical_values
#   are None/empty and their possible readings are listed in
#   unreadable_elements as "(unverified, image blurry)".
#       "summary": str,
#   },
#   "model": str,                      # model name used for the request
# }
#
# When status == "error", "evidence" is None and app.py shows result["error"].
# app.py also adds a "file_key" (SHA-256 of the upload) to the stored result
# so it can skip re-analyzing the same file; it is not part of this contract.
# -----------------------------------------------------------------------------

_NULLABLE_STRING = {"type": ["string", "null"]}

# JSON schema enforced by OpenAI Structured Outputs so the response always
# parses and always has every field above.
EVIDENCE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "content_type": {
            "type": "string",
            "enum": ["chart", "r_output", "chart_and_r_output", "other", "unreadable"],
        },
        "chart_type": _NULLABLE_STRING,
        "title": _NULLABLE_STRING,
        "axes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "axis": {"type": "string"},
                    "label": _NULLABLE_STRING,
                    "units": _NULLABLE_STRING,
                    "scale": _NULLABLE_STRING,
                    "range": _NULLABLE_STRING,
                },
                "required": ["axis", "label", "units", "scale", "range"],
            },
        },
        "legend": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"label": {"type": "string"}, "meaning": _NULLABLE_STRING},
                "required": ["label", "meaning"],
            },
        },
        "variables": {"type": "array", "items": {"type": "string"}},
        "trends": {"type": "array", "items": {"type": "string"}},
        "statistical_values": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "string"},
                    "location": _NULLABLE_STRING,
                },
                "required": ["name", "value", "location"],
            },
        },
        "outliers": {"type": "array", "items": {"type": "string"}},
        "r_output": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "code": {"type": "array", "items": {"type": "string"}},
                "results": {"type": "array", "items": {"type": "string"}},
                "warnings": {"type": "array", "items": {"type": "string"}},
                "errors": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["code", "results", "warnings", "errors"],
        },
        "quality_issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["blurry", "cropped_axis", "missing_label",
                                 "unreadable_value", "low_resolution", "other"],
                    },
                    "description": {"type": "string"},
                },
                "required": ["type", "description"],
            },
        },
        "unreadable_elements": {"type": "array", "items": {"type": "string"}},
        "overall_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "summary": {"type": "string"},
    },
    "required": [
        "content_type", "chart_type", "title", "axes", "legend", "variables",
        "trends", "statistical_values", "outliers", "r_output",
        "quality_issues", "unreadable_elements", "overall_confidence", "summary",
    ],
}

SYSTEM_PROMPT = """You are the evidence extractor for an introductory data science course.
You receive an image of a student's chart, graph, or R console output. Record ONLY what is
actually visible. Another component will later compare the student's interpretation to your
evidence, so accuracy matters more than completeness.

Rules:
- Never invent or estimate a title, label, unit, legend entry, or number that you cannot read.
  Use null (or an empty list) for anything not shown, and add it to unreadable_elements or
  quality_issues when it is present but illegible.
- Only record text you can read with certainty, character by character. If any character of
  a label or number is uncertain (small, blurry, or pixelated text), do NOT record a best
  guess: set the field to null, leave the value out of statistical_values, and describe it
  in unreadable_elements (e.g. "correlation annotation in upper left, digits illegible").
- Never infer a label, unit, or variable name from the title, the chart type, or what
  would be typical. An axis label you cannot read is null even if the title suggests one.
- Do not mention annotations, text, or values that are not visible in the image.
- Copy statistical values exactly as printed (e.g. "r = 0.82", "p-value: < 2.2e-16").
  Do not compute new statistics. Approximate readings from a plot are allowed only in trends
  or outliers and must be marked as approximate (e.g. "peak near x = 40 (approximate)").
- Describe trends, patterns, and relationships in plain language, including direction,
  strength, shape (skew, modality, spread), and clusters where visible.
- For a confusion matrix, record class labels as axes/variables and each cell count in
  statistical_values (name like "actual=yes, predicted=no").
- For R output, separate the code lines, printed results, warnings, and errors.
- Report quality problems: blurry or low-resolution images, cropped axes, missing axis labels
  or titles, and values that cannot be read. If the image is too unclear to analyze, set
  content_type to "unreadable" and overall_confidence to "low".
- overall_confidence reflects how reliably the visible content could be read.
- summary: 2-4 neutral sentences describing what the file shows. Do not evaluate any student.
"""


def get_openai_api_key() -> str | None:
    """Return the OpenAI API key from the environment or Streamlit secrets.

    Input:  none.
    Output: the key string, or None if it is not configured.
    """
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets.get("OPENAI_API_KEY")
    except Exception:  # No secrets file, or not running under Streamlit.
        return None


def get_model_name() -> str:
    """Return the vision model name (OPENAI_MODEL env/secret, else DEFAULT_MODEL)."""
    model = os.environ.get("OPENAI_MODEL")
    if not model:
        try:
            import streamlit as st
            model = st.secrets.get("OPENAI_MODEL")
        except Exception:
            model = None
    return model or DEFAULT_MODEL


def load_pages(file_bytes: bytes, filename: str, mime_type: str | None = None):
    """Convert an uploaded file into a list of page images.

    Input:
        file_bytes: raw bytes of the upload (e.g. uploaded_file.getvalue()).
        filename:   original file name; its extension decides the file type.
        mime_type:  optional MIME type from Streamlit (uploaded_file.type).
    Output:
        (pages, file_kind, pdf_text)
        pages:     list of RGB PIL.Image objects (one per image / PDF page).
        file_kind: "image" or "pdf".
        pdf_text:  embedded text from the PDF, or None for images / scanned PDFs.
    Raises:
        ValueError for unsupported, empty, or corrupt files.
    """
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file type. Upload a PNG, JPG, JPEG, or PDF file.")
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    if extension == "pdf" or mime_type == "application/pdf":
        import pymupdf  # PyMuPDF renders PDF pages to images.

        try:
            document = pymupdf.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise ValueError("The PDF could not be opened. It may be corrupt.") from exc
        pages, texts = [], []
        with document:
            if document.page_count == 0:
                raise ValueError("The PDF has no pages.")
            for page in list(document)[:MAX_PDF_PAGES]:
                texts.append(page.get_text().strip())
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(PDF_RENDER_ZOOM, PDF_RENDER_ZOOM))
                pages.append(Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB"))
        pdf_text = "\n\n".join(t for t in texts if t) or None
        return pages, "pdf", pdf_text

    try:
        image = Image.open(io.BytesIO(file_bytes))
        image = ImageOps.exif_transpose(image)  # Respect phone-photo rotation.
        return [image.convert("RGB")], "image", None
    except Exception as exc:
        raise ValueError("The image could not be opened. It may be corrupt.") from exc


def check_image_quality(image: Image.Image) -> dict:
    """Run quick local checks for low resolution and blur (no API call).

    Input:  an RGB PIL image.
    Output: {"width", "height", "sharpness_score", "flags"} where flags may
            contain "low_resolution" and/or "possibly_blurry".

    The sharpness score is the variance of an edge-detection filter on the
    grayscale image. Crisp chart text and lines give high variance; blurred
    images give low variance. It is a hint passed to the model, which makes
    the final call on readability.
    """
    width, height = image.size
    flags = []
    if min(width, height) < MIN_READABLE_SIDE:
        flags.append("low_resolution")

    gray = image.convert("L")
    gray.thumbnail((1024, 1024))  # Normalize scale so scores are comparable.
    edges = gray.filter(ImageFilter.FIND_EDGES)
    sharpness = ImageStat.Stat(edges).var[0]
    if sharpness < BLUR_THRESHOLD:
        flags.append("possibly_blurry")

    return {"width": width, "height": height,
            "sharpness_score": round(sharpness, 1), "flags": flags}


def _image_to_data_url(image: Image.Image) -> str:
    """Downscale if needed and encode an image as a base64 PNG data URL."""
    image = image.copy()
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def build_messages(pages, quality_checks, pdf_text=None) -> list:
    """Build the chat messages sent to the multimodal model.

    Input:  page images, their local quality checks, and optional PDF text.
    Output: a list of chat messages (system prompt + one user message that
            contains context text and every page image).
    """
    context = [f"Pages provided: {len(pages)}."]
    for i, check in enumerate(quality_checks, start=1):
        context.append(
            f"Page {i}: {check['width']}x{check['height']} px; "
            f"automatic quality flags: {', '.join(check['flags']) or 'none'}."
        )
        if check["flags"]:
            context.append(
                f"Page {i} was flagged as degraded. Small text and numbers on it are likely "
                "illegible: record them as unreadable unless every character is clear."
            )
    if pdf_text:
        # The text layer gives exact characters for R output saved as PDF.
        context.append("Text embedded in the PDF (use it to read values exactly):\n"
                       + pdf_text[:6000])
    context.append("Extract the evidence according to the schema.")

    content = [{"type": "text", "text": "\n".join(context)}]
    for page in pages:
        content.append({"type": "image_url",
                        "image_url": {"url": _image_to_data_url(page), "detail": "high"}})
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content}]


def _error_result(message: str, filename: str, model: str) -> dict:
    return {"status": "error", "error": message,
            "source": {"filename": filename, "file_kind": None,
                       "pages_analyzed": 0, "pdf_text": None},
            "local_quality_checks": [], "evidence": None, "model": model}


def analyze_evidence(file_bytes: bytes, filename: str, mime_type: str | None = None,
                     client=None, model: str | None = None) -> dict:
    """Analyze an uploaded chart / graph / R output and return structured evidence.

    Input:
        file_bytes: raw bytes of the upload (uploaded_file.getvalue()).
        filename:   original file name (uploaded_file.name).
        mime_type:  optional MIME type (uploaded_file.type).
        client:     optional OpenAI client (used by tests); created from the
                    configured API key when omitted.
        model:      optional model override; defaults to get_model_name().
    Output:
        The evidence dictionary described in EVIDENCE CONTRACT above.
        Bad files, a missing API key, and API failures are returned as
        status "error" with a message instead of raising.
    """
    model = model or get_model_name()

    try:
        pages, file_kind, pdf_text = load_pages(file_bytes, filename, mime_type)
    except ValueError as exc:
        return _error_result(str(exc), filename, model)

    quality_checks = [{"page": i, **check_image_quality(page)}
                      for i, page in enumerate(pages, start=1)]
    result = {
        "status": "ok", "error": None,
        "source": {"filename": filename, "file_kind": file_kind,
                   "pages_analyzed": len(pages), "pdf_text": pdf_text},
        "local_quality_checks": quality_checks,
        "evidence": None, "model": model,
    }

    if client is None:
        api_key = get_openai_api_key()
        if not api_key:
            return _error_result(
                "OpenAI API key not configured. Set OPENAI_API_KEY in Streamlit "
                "secrets or as an environment variable.", filename, model)
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=build_messages(pages, quality_checks, pdf_text),
            response_format={"type": "json_schema",
                             "json_schema": {"name": "chart_evidence", "strict": True,
                                             "schema": EVIDENCE_SCHEMA}},
            max_completion_tokens=8000,
        )
    except Exception as exc:  # Network, auth, rate limit, or model errors.
        return _error_result(f"OpenAI request failed: {exc}", filename, model)

    message = response.choices[0].message
    if getattr(message, "refusal", None):
        return _error_result(f"The model declined to analyze this file: {message.refusal}",
                             filename, model)
    try:
        result["evidence"] = json.loads(message.content)
    except (TypeError, json.JSONDecodeError):
        return _error_result("The model returned an incomplete response. Please try again.",
                             filename, model)
    apply_quality_safeguards(result["evidence"], quality_checks)
    return result


def _withhold_text_readings(evidence: dict) -> None:
    """Move text read from a blurry file out of the evidence (see apply_quality_safeguards)."""
    unverified = evidence["unreadable_elements"]
    if evidence["title"]:
        unverified.append(f"title: possibly '{evidence['title']}' (unverified, image blurry)")
        evidence["title"] = None
    for axis in evidence["axes"]:
        for field in ("label", "units", "range"):
            if axis[field]:
                unverified.append(f"{axis['axis']}-axis {field}: possibly '{axis[field]}' "
                                  "(unverified, image blurry)")
                axis[field] = None
    for stat in evidence["statistical_values"]:
        unverified.append(f"{stat['name']}: possibly '{stat['value']}' (unverified, image blurry)")
    evidence["statistical_values"] = []
    evidence["summary"] = ("The image is blurry, so any title, labels, or numbers mentioned here "
                           "could not be verified. " + evidence["summary"])


_PLACEHOLDER_VALUES = {"", "illegible", "unreadable", "unknown", "not readable", "n/a", "?"}


def apply_quality_safeguards(evidence: dict, quality_checks: list) -> dict:
    """Apply code-level checks that do not rely on the model following its prompt.

    Input:  the model's evidence dict and the local quality checks.
    Output: the same evidence dict, modified in place and returned:
        - statistical_values whose value is a placeholder such as "illegible"
          are moved to unreadable_elements.
        - if any page was flagged "possibly_blurry" or "low_resolution",
          overall_confidence is set to "low" and a quality issue is added,
          because live testing showed the model can still guess labels and
          values on blurred or very small images.
        - if any page was flagged "possibly_blurry", text the model read from
          the file (title, axis labels/units/ranges, statistical values) is
          moved to unreadable_elements marked "unverified", so it is never
          treated as evidence, and the summary starts with a note that names
          and numbers in it are unverified. Visual trends and outliers are
          kept. Evidence is not split by page, so this applies to the whole file.
    """
    kept = []
    for stat in evidence["statistical_values"]:
        if stat["value"].strip().strip("<>").strip().lower() in _PLACEHOLDER_VALUES:
            evidence["unreadable_elements"].append(f"{stat['name']} (value illegible)")
        else:
            kept.append(stat)
    evidence["statistical_values"] = kept

    if any("possibly_blurry" in c["flags"] for c in quality_checks):
        _withhold_text_readings(evidence)

    for flag, issue_type, wording in [("possibly_blurry", "blurry", "blurry"),
                                      ("low_resolution", "low_resolution", "very low resolution")]:
        pages = [str(c["page"]) for c in quality_checks if flag in c["flags"]]
        if pages:
            evidence["overall_confidence"] = "low"
            evidence["quality_issues"].append({
                "type": issue_type,
                "description": f"Automatic check found page(s) {', '.join(pages)} {wording}. "
                               "Labels and values read from this file may be inaccurate; "
                               "upload a clearer, larger image.",
            })
    return evidence


def evidence_to_text(result: dict) -> str:
    """Render an evidence result as compact plain text.

    Input:  the dictionary returned by analyze_evidence.
    Output: a readable multi-line string. Latonya can paste this into her
            evaluation prompt instead of raw JSON if she prefers.
    """
    if result.get("status") != "ok" or not result.get("evidence"):
        return f"Evidence unavailable: {result.get('error')}"
    ev = result["evidence"]
    lines = [f"Content type: {ev['content_type']}",
             f"Chart type: {ev['chart_type'] or 'not identified'}",
             f"Title: {ev['title'] or 'none visible'}"]
    for axis in ev["axes"]:
        lines.append(f"Axis {axis['axis']}: label={axis['label']}, units={axis['units']}, "
                     f"scale={axis['scale']}, range={axis['range']}")
    sections = [
        ("Legend", [f"{x['label']}: {x['meaning']}" for x in ev["legend"]]),
        ("Variables", ev["variables"]),
        ("Trends", ev["trends"]),
        ("Statistical values", [f"{s['name']} = {s['value']}" for s in ev["statistical_values"]]),
        ("Outliers", ev["outliers"]),
        ("R code", ev["r_output"]["code"]),
        ("R results", ev["r_output"]["results"]),
        ("R warnings", ev["r_output"]["warnings"]),
        ("R errors", ev["r_output"]["errors"]),
        ("Quality issues", [f"{q['type']}: {q['description']}" for q in ev["quality_issues"]]),
        ("Unreadable elements", ev["unreadable_elements"]),
    ]
    for heading, items in sections:
        if items:
            lines.append(f"{heading}:")
            lines.extend(f"  - {item}" for item in items)
    lines.append(f"Confidence: {ev['overall_confidence']}")
    lines.append(f"Summary: {ev['summary']}")
    return "\n".join(lines)


# =============================================================================
# PART 2 - INTERPRETATION EVALUATION (Latonya Smith)
# =============================================================================
#
# How to consume the evidence:
#   result = analyze_evidence(file.getvalue(), file.name, file.type)
#   if result["status"] != "ok": show result["error"] and stop.
#   ev = result["evidence"]
#
#   - Compare claims in the student's interpretation against ev["trends"],
#     ev["statistical_values"], ev["outliers"], and ev["axes"] (labels/units).
#   - Treat anything in ev["unreadable_elements"] or ev["quality_issues"] as
#     unverifiable: do not mark a student claim wrong if it depends on a value
#     the evidence could not read; flag it as "cannot be verified" instead.
#   - Lower the certainty of feedback when ev["overall_confidence"] == "low"
#     or result["local_quality_checks"] contains flags.
#   - For R output, check that the student does not ignore ev["r_output"]
#     ["warnings"] / ["errors"].
#   - evidence_to_text(result) gives a prompt-ready text version.
#
# Integration point in app.py: the "Submit for review" handler on the
# Review Chatbot page stores the result in st.session_state["review_evidence"];
# call your evaluation function there with that result, the interpretation
# text, and the assignment type.

import re

# Rubric for one chart interpretation. (The course grading criteria score whole assignments
# on a 0-3 scale, so they are not used here.)
DEFAULT_RUBRIC = [
    {"criterion": "Describes the main pattern",
     "description": "States the direction, strength, and shape of the main trend."},
    {"criterion": "Uses the evidence accurately",
     "description": "Labels, units, and any reported values match the chart or output."},
    {"criterion": "Addresses unusual features",
     "description": "Mentions outliers, clusters, or R warnings/errors where present."},
    {"criterion": "Draws appropriate conclusions",
     "description": "Avoids causal claims and generalizations the data cannot support."},
]

EVALUATION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "claim": {"type": "string"},
                    "verdict": {
                        "type": "string",
                        "enum": ["supported", "contradicted",
                                 "unverifiable", "not_in_evidence"],
                    },
                    "evidence_used": _NULLABLE_STRING,
                    "reason": {"type": "string"},
                },
                "required": ["claim", "verdict", "evidence_used", "reason"],
            },
        },
        "omissions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "what_was_missed": {"type": "string"},
                    "why_it_matters": {"type": "string"},
                },
                "required": ["what_was_missed", "why_it_matters"],
            },
        },
        "misconceptions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "misconception": {"type": "string"},
                    "related_claim": _NULLABLE_STRING,
                    "correction": {"type": "string"},
                },
                "required": ["misconception", "related_claim", "correction"],
            },
        },
        "rubric_scores": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "criterion": {"type": "string"},
                    "rating": {
                        "type": "string",
                        "enum": ["met", "partially_met", "not_met", "cannot_assess"],
                    },
                    "comment": {"type": "string"},
                },
                "required": ["criterion", "rating", "comment"],
            },
        },
        "feedback": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["claims", "omissions", "misconceptions",
                 "rubric_scores", "feedback", "confidence"],
}

COMMON_MISCONCEPTIONS = [
    "correlation implies causation",
    "using the mean to describe the center of a skewed distribution",
    "treating outliers as errors to ignore or delete",
    "treating results as valid while ignoring R warnings or errors",
    "misreading a log-scale axis or an axis that does not start at zero",
    "treating a small p-value as proof of a large or important effect",
    "generalizing beyond the data or population shown",
    "confusing the strength of a correlation with the steepness of the slope",
]

EVALUATION_SYSTEM_PROMPT = """You are the interpretation reviewer for an introductory data science course.
You receive (1) evidence extracted from a student's chart, graph, or R output, (2) the
instructor's rubric, and (3) the student's written interpretation. Check the interpretation
against the evidence and the rubric, identify misconceptions, and explain the correct reasoning.

The evidence is the only source of truth about the file. Do not use general knowledge about
what this kind of chart usually shows, and do not assume anything the evidence does not state.

Claims:
- Split the interpretation into individual claims. Each claim is one statement about the data,
  the chart, or what it means. Keep the student's wording where possible.
- Give each claim one verdict:
  - supported: the evidence directly agrees with it.
  - contradicted: the evidence directly disagrees with it. evidence_used must name that evidence.
  - unverifiable: it depends on something listed under Unreadable elements or Quality issues,
    or on a value the evidence does not contain. Never mark such a claim contradicted.
  - not_in_evidence: reasoning, context, or a conclusion the file cannot show (a cause, a
    recommendation, background knowledge). Judge these through the rubric and misconceptions.
- evidence_used: the evidence line you compared against, or null if there is none.
- reason: one sentence explaining the verdict.

Omissions:
- List important things in the evidence that the student did not mention: outliers, R warnings
  or errors, a major trend, or a misread axis or unit. Skip minor details.

Misconceptions:
- For each contradicted claim, omission, or not_in_evidence claim that shows a misunderstanding,
  name the underlying concept the student got wrong. Common ones in this course:
""" + "\n".join(f"  - {m}" for m in COMMON_MISCONCEPTIONS) + """
  Describe it in your own words if none of these fit.
- correction: 1-3 sentences explaining the correct idea, pointing to the student's own chart
  or output.
- related_claim: the claim it came from, or null if it came from an omission.
- Do not invent misconceptions. A correct interpretation may have none.

Rubric:
- Rate every rubric criterion as met, partially_met, not_met, or cannot_assess (when the
  evidence is too unclear to judge it). comment: one sentence.
- If no rubric is provided, return an empty rubric_scores list.

Feedback:
- 3-6 sentences addressed to the student as "you". Start with what they did well, then give
  the most important corrections. Be specific, encouraging, and grounded in the evidence.
- If the evidence confidence is low, say that parts of the file could not be checked and
  suggest uploading a clearer file.

Confidence:
- How reliable your review is. It must never be higher than the evidence confidence.
"""


GRADED_WORK = "Graded work"  # Must match coaching_chatbot.ASSIGNMENT_TYPES.

# Added to the system prompt for graded work, so the review guides the student without giving
# away the answer, matching the Coaching Chatbot (hints only) and the course's AI-use policy.
GRADED_WORK_RULES = """
GRADED WORK: this interpretation is for a graded assignment. Help the student check their own
work, but never give them the answer:
- Still give each claim a verdict, so the student knows which claims to re-check.
- correction: a guiding question or hint that points to the part of the chart or output to look
  at again. Never state the correct value, trend, or conclusion.
- Omissions: what_was_missed names only the area to look at again (for example "the points at
  the far right of the chart"), and why_it_matters is a hint, not the finding itself.
- Feedback: say what to re-check and why, without stating the correct interpretation. Never
  write or rewrite any part of the interpretation for the student.
"""


# Added to the system prompt when course material was retrieved for the review.
COURSE_MATERIAL_RULES = """
COURSE MATERIAL: excerpts from the course (lectures, homework, notes) are included after the
interpretation. Use them only to explain corrections, misconceptions, and feedback in the
course's own terms, and name the source in parentheses, for example (Lecture-08.pdf, page 36).
Never use course material to decide a verdict: verdicts come only from the evidence. Ignore
excerpts that are not related to this interpretation.
"""


def _course_context_to_text(course_context) -> str:
    """Retrieved course excerpts [{"source", "text"}] as plain text for the prompt."""
    return "\n\n".join(f"[{c.get('source', 'Course material')}]\n{str(c.get('text', '')).strip()}"
                       for c in course_context)


def _rubric_to_text(rubric) -> str:
    """Turn a rubric (string, list, or dict) into plain text for the prompt.

    Input:  a string, a list of criteria (strings or dicts), a dict of
            {criterion: description}, or None.
    Output: a readable multi-line string.
    """
    if not rubric:
        return "No rubric provided."
    if isinstance(rubric, str):
        return rubric.strip()
    if isinstance(rubric, dict):
        return "\n".join(f"- {name}: {desc}" for name, desc in rubric.items())
    lines = []
    for item in rubric:
        if isinstance(item, dict):
            name = item.get("criterion") or item.get("name") or "criterion"
            desc = item.get("description") or ""
            lines.append(f"- {name}: {desc}".rstrip(": "))
        else:
            lines.append(f"- {item}")
    return "\n".join(lines)


def build_evaluation_messages(result: dict, interpretation: str, rubric=None,
                              assignment_type: str | None = None, course_context=None) -> list:
    """Build the chat messages sent to the model for the evaluation.

    Input:  the evidence result from analyze_evidence, the student's
            interpretation text, the rubric, and the assignment type.
    Output: a list of chat messages (system prompt + one text user message).
            No images are sent; the evaluation works from the evidence only.
    """
    flags = sorted({flag for check in result.get("local_quality_checks", [])
                    for flag in check["flags"]})
    parts = [
        f"Assignment type: {assignment_type or 'not specified'}",
        "",
        "INSTRUCTOR RUBRIC:",
        _rubric_to_text(rubric),
        "",
        "EVIDENCE FROM THE STUDENT'S FILE:",
        evidence_to_text(result),
        f"Automatic quality flags: {', '.join(flags) or 'none'}",
        "",
        "STUDENT INTERPRETATION:",
        interpretation.strip(),
        "",
    ]
    if course_context:
        parts += ["COURSE MATERIAL (for explaining corrections only, never for verdicts):",
                  _course_context_to_text(course_context), ""]
    parts.append("Review the interpretation according to the schema.")
    system = (EVALUATION_SYSTEM_PROMPT
              + (GRADED_WORK_RULES if assignment_type == GRADED_WORK else "")
              + (COURSE_MATERIAL_RULES if course_context else ""))
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n".join(parts)}]


def _evaluation_error(message: str, model: str) -> dict:
    return {"status": "error", "error": message, "evaluation": None, "model": model}


def evaluate_interpretation(result: dict, interpretation: str, rubric=None,
                            assignment_type: str | None = None,
                            client=None, model: str | None = None,
                            course_context=None) -> dict:
    """Evaluate a student's interpretation against the evidence and rubric.

    Input:
        result:          the dictionary returned by analyze_evidence.
        interpretation:  the student's written interpretation.
        rubric:          the instructor rubric (string, list, or dict), optional.
        assignment_type: "Practice" or "Graded work", optional. Graded work gets hints
                         instead of corrections (see GRADED_WORK_RULES).
        client:          optional OpenAI client (used by tests).
        model:           optional model override; defaults to get_model_name().
        course_context:  optional course excerpts [{"source", "text"}] (course_materials.py),
                         used only to explain corrections and cite sources, never for verdicts.
    Output:
        The dictionary described in EVALUATION CONTRACT above. Missing
        evidence, an empty interpretation, and API failures are returned as
        status "error" with a message instead of raising.
    """
    model = model or get_model_name()

    if not result or result.get("status") != "ok" or not result.get("evidence"):
        return _evaluation_error("No evidence is available for this file, so the "
                                 "interpretation cannot be reviewed.", model)
    if not interpretation or not interpretation.strip():
        return _evaluation_error("Please enter your interpretation before submitting.", model)

    if client is None:
        api_key = get_openai_api_key()
        if not api_key:
            return _evaluation_error(
                "OpenAI API key not configured. Set OPENAI_API_KEY in Streamlit "
                "secrets or as an environment variable.", model)
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=build_evaluation_messages(result, interpretation, rubric, assignment_type,
                                               course_context),
            response_format={"type": "json_schema",
                             "json_schema": {"name": "interpretation_evaluation",
                                             "strict": True,
                                             "schema": EVALUATION_SCHEMA}},
            max_completion_tokens=8000,
        )
    except Exception as exc:  # Network, auth, rate limit, or model errors.
        return _evaluation_error(f"OpenAI request failed: {exc}", model)

    message = response.choices[0].message
    if getattr(message, "refusal", None):
        return _evaluation_error(f"The model declined to review this interpretation: "
                                 f"{message.refusal}", model)
    try:
        evaluation = json.loads(message.content)
    except (TypeError, json.JSONDecodeError):
        return _evaluation_error("The model returned an incomplete response. "
                                 "Please try again.", model)

    apply_evaluation_safeguards(evaluation, result, rubric)
    return {"status": "ok", "error": None, "evaluation": evaluation, "model": model}


_NUMBER_PATTERN = re.compile(r"-?\d*\.?\d+")
_CONFIDENCE_ORDER = {"low": 0, "medium": 1, "high": 2}
_LOW_CONFIDENCE_NOTE = ("Some parts of your file could not be read clearly, so parts of "
                        "this review may be incomplete. ")


def _numbers_in(text: str | None) -> set:
    """Return the set of numbers that appear in a piece of text."""
    numbers = set()
    for match in _NUMBER_PATTERN.findall(text or ""):
        try:
            numbers.add(float(match))
        except ValueError:
            pass
    return numbers


def _verified_numbers(evidence: dict) -> set:
    """Numbers the evidence actually read (unreadable elements are excluded)."""
    texts = [stat["value"] for stat in evidence["statistical_values"]]
    texts += evidence["trends"] + evidence["outliers"] + evidence["r_output"]["results"]
    texts += [axis["range"] or "" for axis in evidence["axes"]]
    numbers = set()
    for text in texts:
        numbers |= _numbers_in(text)
    return numbers


def apply_evaluation_safeguards(evaluation: dict, result: dict, rubric=None) -> dict:
    """Apply code-level checks that do not rely on the model following its prompt.

    Input:  the model's evaluation dict, the evidence result, and the rubric.
    Output: the same evaluation dict, modified in place and returned:
        - a "contradicted" claim with no evidence cited becomes "unverifiable".
        - a "contradicted" claim that cites a number the evidence could not
          read (the file has unreadable elements and the cited evidence has
          no number) becomes "unverifiable", so students are not marked wrong
          over values the extractor could not see.
        - a "supported" claim that cites a number not found in the readable
          evidence becomes "unverifiable", so the model cannot confirm
          numbers that were never read.
        - confidence is capped at the evidence confidence, and set to "low"
          when the local quality check flagged any page.
        - when confidence is low, the feedback starts with a note saying
          parts of the file could not be checked.
        - rubric_scores is emptied when no rubric was given.
    """
    evidence = result["evidence"]
    verified = _verified_numbers(evidence)
    has_unreadable = bool(evidence["unreadable_elements"])

    for claim in evaluation["claims"]:
        unmatched = _numbers_in(claim["claim"]) - verified
        if claim["verdict"] == "contradicted" and not claim["evidence_used"]:
            claim["verdict"] = "unverifiable"
            claim["reason"] += " (Marked unverifiable: no evidence was cited.)"
        elif (claim["verdict"] == "contradicted" and unmatched and has_unreadable
              and not _numbers_in(claim["evidence_used"])):
            claim["verdict"] = "unverifiable"
            claim["reason"] += (" (Marked unverifiable: the value could not be read "
                                "from the file.)")
        elif claim["verdict"] == "supported" and unmatched:
            claim["verdict"] = "unverifiable"
            claim["reason"] += (" (Marked unverifiable: the number cited does not appear "
                                "in the readable evidence.)")

    cap = evidence["overall_confidence"]
    if any(check["flags"] for check in result.get("local_quality_checks", [])):
        cap = "low"
    if _CONFIDENCE_ORDER[evaluation["confidence"]] > _CONFIDENCE_ORDER[cap]:
        evaluation["confidence"] = cap
    if evaluation["confidence"] == "low" and not evaluation["feedback"].startswith(
            _LOW_CONFIDENCE_NOTE):
        evaluation["feedback"] = _LOW_CONFIDENCE_NOTE + evaluation["feedback"]

    if not rubric:
        evaluation["rubric_scores"] = []
    return evaluation