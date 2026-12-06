# Owner: Jamie Sterling
# Audio input/output, chart input and example charts for the coach, and explanations of uploaded or course images.

from __future__ import annotations
import base64
import hashlib
import io
import json
import math
import os
import re
from functools import partial
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
from coaching_chatbot import coach, effective_mode
from review_chatbot import (MAX_IMAGE_SIDE, SUPPORTED_EXTENSIONS, analyze_evidence,
                          check_image_quality, get_model_name, get_openai_api_key, load_pages)

no_key_message = ("OpenAI API key not configured. Set OPENAI_API_KEY in Streamlit "
                  "secrets or as an environment variable.")

def get_setting(name: str, default: str) -> str:
    """Read an optional setting from the environment, then Streamlit secrets.
    Input:  the setting name (e.g. "OPENAI_TTS_VOICE") and a default value.
    Output: the configured value, or the default when it is not set.
    Same lookup order as review_chatbot.get_model_name()."""
    value = os.environ.get(name)
    if not value:
        try:
            import streamlit as st
            value = st.secrets.get(name)
        except Exception:  # No secrets file, or not running under Streamlit
            value = None
    return value or default

def file_key(data: bytes) -> str:
    """SHA-256 of some bytes. app.py uses the same hash as "file_key" for uploads,
    so a chart analyzed on the Review Chatbot page can be matched on the coach page."""
    return hashlib.sha256(data).hexdigest()

def _get_client(client):
    """Return (client, error_message). Tests pass their own fake client. Otherwise a real OpenAI client is created
    from the configured key; if there is no key, 
    the error message explains how to add one and the caller returns it as status "error"."""
    if client is not None:
        return client, None
    api_key = get_openai_api_key()
    if not api_key:
        return None, no_key_message
    from openai import OpenAI
    return OpenAI(api_key=api_key), None


# ===========================================================================
# PART 1 - AUDIO INPUT (speech-to-text)
# ===========================================================================
DEFAULT_TRANSCRIBE_MODEL = "gpt-4o-mini-transcribe"

AUDIO_MIME_TYPES = {
    "wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4", "mp4": "audio/mp4",
    "mpeg": "audio/mpeg", "mpga": "audio/mpeg", "webm": "audio/webm",
    "ogg": "audio/ogg", "oga": "audio/ogg", "flac": "audio/flac",
}
SUPPORTED_AUDIO_EXTENSIONS = set(AUDIO_MIME_TYPES)
# Other names browsers use for the same formats.
_MIME_ALIASES = {"audio/x-wav": "wav", "audio/wave": "wav", "audio/vnd.wave": "wav",
                 "audio/mp3": "mp3", "audio/x-m4a": "m4a", "audio/x-flac": "flac"}

MAX_AUDIO_BYTES = 25 * 1024 * 1024  # OpenAI's upload limit for transcription
MIN_AUDIO_BYTES = 1000              # Below this the clip is a fraction of a second

# The course is taught in English. Fixing the language makes short clips more
# accurate; set this to None to let the model detect the language instead.
TRANSCRIPTION_LANGUAGE = "en"

# A short vocabulary hint so course terms are spelled correctly
# ("ggplot" instead of "gee gee plot", "p-value" instead of "pea value").
TRANSCRIPTION_PROMPT = ("Introductory data science and R terms: scatterplot, histogram, "
                        "boxplot, residuals, regression, correlation, p-value, R-squared, "
                        "median, outlier, skewed, ggplot, dplyr, lm(), summary(), data frame.")

def _audio_extension(filename: str | None, mime_type: str | None) -> str:
    """Work out the audio format from the file name, falling back to the MIME type.
    Output: a key of AUDIO_MIME_TYPES (e.g. "wav"), or "" when the type is unsupported.
    """
    name = (filename or "").lower()
    extension = name.rsplit(".", 1)[-1] if "." in name else ""
    if extension in AUDIO_MIME_TYPES:
        return extension
    mime = (mime_type or "").split(";")[0].strip().lower()  # "audio/webm;codecs=opus" -> "audio/webm"
    for ext, known in AUDIO_MIME_TYPES.items():
        if known == mime:
            return ext
    return _MIME_ALIASES.get(mime, "")

def _transcription_result(model: str, text: str | None = None, error: str | None = None) -> dict:
    return {"status": "error" if error else "ok", "error": error, "text": text, "model": model}

def transcribe_audio(audio_bytes: bytes, filename: str | None = "recording.wav",
                     mime_type: str | None = None, client=None, model: str | None = None) -> dict:
    """Convert a spoken recording into text.
    Input:
        audio_bytes: raw bytes of the recording (uploaded_file.getvalue()).
        filename:    file name; its extension tells us the audio format.
        mime_type:   optional MIME type (uploaded_file.type), used when the name has no usable extension.
        client:      optional OpenAI client (used by tests).
        model:       optional model override; default OPENAI_TRANSCRIBE_MODEL
                     setting, else DEFAULT_TRANSCRIBE_MODEL.
    Output: a dict with these keys
        "status": "ok" or "error".
        "error":  the message to show when status is "error", else None.
        "text":   the transcript (None on error).
        "model":  the speech-to-text model used.
        Bad files, a missing key, and API failures come back as status "error"
        instead of raising.
    """
    model = model or get_setting("OPENAI_TRANSCRIBE_MODEL", DEFAULT_TRANSCRIBE_MODEL)

# 1. Check the file locally before spending an API call on it.
    extension = _audio_extension(filename, mime_type)
    if not extension:
        return _transcription_result(model, error="Unsupported audio type. Use WAV, MP3, "
                                                  "M4A, WEBM, OGG, or FLAC.")
    if not audio_bytes:
        return _transcription_result(model, error="The recording is empty.")
    if len(audio_bytes) < MIN_AUDIO_BYTES:
        return _transcription_result(model, error="The recording is too short. Hold the "
                                                  "microphone button a little longer.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return _transcription_result(model, error="The recording is larger than 25 MB. "
                                                  "Record a shorter clip.")
    client, key_error = _get_client(client)
    if key_error:
        return _transcription_result(model, error=key_error)

# 2. Send the audio. The file goes as a (name, bytes, MIME type) tuple, so
    #nothing is written to disk. The name's extension tells OpenAI the format.
    request = {"model": model,
               "file": (f"recording.{extension}", audio_bytes, AUDIO_MIME_TYPES[extension]),
               "prompt": TRANSCRIPTION_PROMPT}
    if TRANSCRIPTION_LANGUAGE:
        request["language"] = TRANSCRIPTION_LANGUAGE
    try:
        response = client.audio.transcriptions.create(**request)
    except Exception as exc:  # Network, auth, rate limit, or bad audio.
        return _transcription_result(model, error=f"OpenAI transcription failed: {exc}")

# 3. The SDK returns an object with .text (or a plain string for
    #    response_format="text"). Collapse stray whitespace and newlines.
    text = response if isinstance(response, str) else getattr(response, "text", "")
    text = " ".join((text or "").split())
    if not text:
        return _transcription_result(model, error="No speech was detected. Try again, a "
                                                  "little closer to the microphone.")
    return _transcription_result(model, text=text)

# =========================================================================
# PART 2 - AUDIO OUTPUT (text-to-speech)
# =========================================================================
DEFAULT_TTS_MODEL = "gpt-4o-mini-tts"
DEFAULT_TTS_VOICE = "coral"
# Built-in voices for gpt-4o-mini-tts (for a voice picker if the UI adds one).

TTS_VOICES = ["alloy", "ash", "ballad", "coral", "echo", "fable",
              "nova", "onyx", "sage", "shimmer", "verse"]
MAX_TTS_CHARS = 4096 # OpenAI's input limit per speech request.
TTS_FORMAT, TTS_MIME_TYPE = "mp3", "audio/mpeg"

TTS_INSTRUCTIONS = ("Speak like a friendly, patient teaching assistant in an introductory "
                    "data science course. Use a clear, moderate pace. Read statistical "
                    "notation naturally: 'p < 0.05' as 'p less than zero point zero five', "
                    "'R^2' as 'R squared', and 'r = 0.82' as 'r equals zero point eight two'.")

# Regular expressions that remove Markdown so the voice does not read symbols
# aloud ("asterisk asterisk"). Coach answers use bold text, numbered steps,
# bullets, and sometimes R code.
_CODE_BLOCK = re.compile(r"```.*?(?:```|$)", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_BOLD = re.compile(r"(\*\*|__)(.+?)\1", re.DOTALL)
_ITALIC = re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])")
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]*", re.MULTILINE)
_BULLET = re.compile(r"^[ \t]*[-*+•][ \t]+", re.MULTILINE)
_QUOTE = re.compile(r"^[ \t]*>[ \t]?", re.MULTILINE)
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️]")
_SENTENCE_END = re.compile(r"[.!?](?=\s)|\n")

def prepare_text_for_speech(text: str) -> tuple:
    """Clean Markdown out of a response and fit it within the speech API limit.
    Input:  the text shown on screen (may contain Markdown and code).
    Output: (spoken_text, truncated)
        spoken_text: plain sentences for the voice. Code blocks are replaced
                     with a short spoken note, because reading code aloud is
                     not useful; the code stays on screen.
        truncated:   True when the text was cut at a sentence boundary to stay
                     under MAX_TTS_CHARS.
    """

    spoken = _CODE_BLOCK.sub(" (The code is shown on screen.) ", text or "")
    spoken = _LINK.sub(r"\1", spoken)
    spoken = _INLINE_CODE.sub(r"\1", spoken)
    spoken = _BOLD.sub(r"\2", spoken)
    spoken = _ITALIC.sub(r"\1", spoken)
    spoken = _HEADING.sub("", spoken)
    spoken = _BULLET.sub("", spoken)
    spoken = _QUOTE.sub("", spoken)
    spoken = _EMOJI.sub("", spoken)
    # Keep line breaks (they become natural pauses) but drop blank lines and extra spaces.
    lines = [" ".join(line.split()) for line in spoken.splitlines()]
    spoken = "\n".join(line for line in lines if line)

    if len(spoken) <= MAX_TTS_CHARS:
        return spoken, False
    # Too long: cut at the last sentence end inside the limit (or hard-cut if none).
    window = spoken[:MAX_TTS_CHARS]
    ends = [m.end() for m in _SENTENCE_END.finditer(window)]
    cut = ends[-1] if ends and ends[-1] > MAX_TTS_CHARS // 2 else MAX_TTS_CHARS
    return window[:cut].strip(), True

def _speech_result(model: str, voice: str, audio: bytes | None = None,
                   truncated: bool = False, error: str | None = None) -> dict:
    return {"status": "error" if error else "ok", "error": error, "audio": audio,
            "mime_type": TTS_MIME_TYPE, "truncated": truncated, "voice": voice, "model": model}


def _response_bytes(response) -> bytes | None:
    """Get the audio bytes out of the SDK's binary response object."""
    if isinstance(response, (bytes, bytearray)):
        return bytes(response)
    content = getattr(response, "content", None)
    if isinstance(content, (bytes, bytearray)):
        return bytes(content)
    if hasattr(response, "read"):
        return response.read()
    return None

def synthesize_speech(text: str, voice: str | None = None, client=None,
                      model: str | None = None) -> dict:
    """Convert a response into spoken MP3 audio.
    Input:
        text:   the coach answer or review feedback (Markdown is fine).
        voice:  optional voice name from TTS_VOICES; default OPENAI_TTS_VOICE
                setting, else DEFAULT_TTS_VOICE.
        client: optional OpenAI client (used by tests).
        model:  optional model override; default OPENAI_TTS_MODEL setting,
                else DEFAULT_TTS_MODEL.
    Output: a dict with these keys (never raises)
        "status":    "ok" or "error".
        "error":     the message to show when status is "error", else None.
        "audio":     MP3 bytes ready for st.audio (None on error).
        "mime_type": "audio/mpeg".
        "truncated": True if the text was cut to stay under MAX_TTS_CHARS.
        "voice", "model": the voice and text-to-speech model used."""
    
    model = model or get_setting("OPENAI_TTS_MODEL", DEFAULT_TTS_MODEL)
    voice = voice or get_setting("OPENAI_TTS_VOICE", DEFAULT_TTS_VOICE)

    spoken, truncated = prepare_text_for_speech(text)
    if not spoken:
        return _speech_result(model, voice, error="There is no text to read aloud.")

    client, key_error = _get_client(client)
    if key_error:
        return _speech_result(model, voice, error=key_error)

    request = {"model": model, "voice": voice, "input": spoken, "response_format": TTS_FORMAT}
    if not model.startswith("tts-1"):  # tts-1 / tts-1-hd do not accept instructions.
        request["instructions"] = TTS_INSTRUCTIONS
    try:
        response = client.audio.speech.create(**request)
        audio = _response_bytes(response)
    except Exception as exc:  # Network, auth, rate limit, or an unknown voice.
        return _speech_result(model, voice, error=f"OpenAI text-to-speech failed: {exc}")
    if not audio:
        return _speech_result(model, voice, error="The speech service returned no audio. "
                                                  "Please try again.")
    return _speech_result(model, voice, audio=audio, truncated=truncated)

#============================================================================
# PART 3 - VISUALIZATION INPUT (chart or R output -> evidence for the chatbot)
# ===========================================================================
def analyze_chart_upload(file_bytes: bytes, filename: str, mime_type: str | None = None,
                         client=None, model: str | None = None) -> dict:
    """Read a chart or R output for the chatbot.
    Input:  the same arguments as review_chatbot.analyze_evidence.
    Output: the EVIDENCE CONTRACT dict from review_chatbot.py, plus "file_key".
            Errors come back as status "error" (analyze_evidence never raises)."""
    result = analyze_evidence(file_bytes, filename, mime_type, client=client, model=model)
    result["file_key"] = file_key(file_bytes) if file_bytes else None
    return result

def evidence_brief(result: dict | None) -> str:
    """One-line description of an evidence result for the UI, e.g. 'scatterplot "Hours vs. score", high confidence'."""
    if not result or result.get("status") != "ok" or not result.get("evidence"):
        return "could not be read"
    ev = result["evidence"]
    kind = ev.get("chart_type") or ev["content_type"].replace("_", " ")
    title = f' "{ev["title"]}"' if ev.get("title") else ""
    return f"{kind}{title}, {ev['overall_confidence']} confidence"

#============================================================================
# PART 4 - VISUALIZATION OUTPUT (example charts drawn for the student)
# ===========================================================================
ILLUSTRATIONS_IN_GRADED_WORK = False
PRACTICE_MODE = "Practice question"       # Must match coaching_chatbot.MODES.
GRADED_WORK = "Graded work"               # Must match coaching_chatbot.ASSIGNMENT_TYPES.
FOOTNOTE = "Example drawn with made-up data. It is not your file."
PRACTICE_TITLE = "Practice chart"
PRACTICE_CAPTION = "Made-up data for the practice question. Look closely before you answer."
PLANNER_MAX_COMPLETION_TOKENS = 3000      # Room for reasoning tokens on reasoning models.

# ---- 4a. Chart styling
CHART_THEME = {
    "surface": "#151b23",   # chart background (same as the app's sidebar and cards)
    "text": "#e6edf3",      # titles, axis labels, values
    "muted": "#8b949e",     # tick labels, notes, footnote
    "grid": "#232a33",      # gridlines, one step off the background
    "axis": "#30363d",      # axis lines and tick marks
    "blue": "#3987e5",      # main data color
    "orange": "#d95926",    # second series / highlight (fit lines, mean, outlier)
    "aqua": "#199e70",      # third series (median, second fit line)
    "ramp": ("#1c5cab", "#cde2fb"),  # one-hue sequential scale: low -> high
}
CHART_DPI = 150
SIZE_ONE_PANEL, SIZE_TWO_PANELS, SIZE_SQUARE = (7.0, 4.3), (10.0, 4.3), (5.6, 4.8)

def _style_axes(ax, grid: str | None = "y") -> None:
    """Apply CHART_THEME to one set of axes.
    grid: "y", "x", "both", or None for which gridlines to draw.
    """
    t = CHART_THEME
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(which="both", color=t["axis"], labelcolor=t["muted"], labelsize=9,
                   length=3, width=0.8)
    # Plain tick numbers (2012, 2014, ...) instead of offsets like "+2.01e3".
    for axis in (ax.xaxis, ax.yaxis):
        try:
            axis.get_major_formatter().set_useOffset(False)
            axis.get_major_formatter().set_scientific(False)
        except AttributeError:  # Not a numeric formatter.
            pass
    ax.set_axisbelow(True)  # Gridlines behind the data.
    if grid:
        ax.grid(True, axis=grid, color=t["grid"], linewidth=0.8, linestyle="-")

def _panels(fig, count: int = 1, grid: str | None = "y", sharey: bool = False) -> list:
    """Create 1 or 2 side-by-side styled axes (small multiples share one style)."""
    axes = fig.subplots(1, count, sharey=sharey, squeeze=False)[0]
    for ax in axes:
        _style_axes(ax, grid)
    return list(axes)

def _axis_labels(ax, spec: dict, x: bool = True, y: bool = True) -> None:
    if x and spec.get("x_label"):
        ax.set_xlabel(spec["x_label"], color=CHART_THEME["text"], fontsize=10, labelpad=6)
    if y and spec.get("y_label"):
        ax.set_ylabel(spec["y_label"], color=CHART_THEME["text"], fontsize=10, labelpad=6)

def _note(ax, text: str) -> None:
    """A one-line key fact above the plot (e.g. "r = 0.93"). Placed outside the
    data area so it never covers points."""
    ax.set_title(text, loc="left", fontsize=9.5, color=CHART_THEME["muted"], pad=6)

def _panel_title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=10, color=CHART_THEME["text"], pad=6)

def _legend(ax, loc: str = "best", handles=None) -> None:
    ax.legend(handles=handles, loc=loc, frameon=False, fontsize=9,
              labelcolor=CHART_THEME["text"])

def _scatter(ax, x, y, color: str | None = None) -> None:
    """Dots with a thin ring in the background color, so overlapping dots stay distinct."""
    ax.scatter(x, y, s=34, color=color or CHART_THEME["blue"],
               edgecolors=CHART_THEME["surface"], linewidths=1.0, zorder=3)

def _fit_line(ax, x, y, color: str, label: str | None) -> float:
    """Draw the least-squares straight line through (x, y); return its slope."""
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(np.min(x), np.max(x), 50)
    ax.plot(xs, slope * xs + intercept, color=color, linewidth=2,
            solid_capstyle="round", label=label, zorder=4)
    return float(slope)

def _ramp_cmap():
    return LinearSegmentedColormap.from_list("learndata_ramp", list(CHART_THEME["ramp"]))

def _ink_on(rgba) -> str:
    """White or near-black text, whichever reads better on a filled cell."""
    def channel(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(c) for c in rgba[:3])
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#0b0b0b" if luminance > 0.4 else "#ffffff"

def _to_range(values, target, source=None):
    """Linearly rescale values so source (default: their own min/max) maps onto
    target (lo, hi). The shape of the data is unchanged; only the units move,
    so "Hours studied" can run 0-10 while "Exam score" runs 40-100."""
    values = np.asarray(values, dtype=float)
    lo, hi = target
    src_lo, src_hi = source if source else (values.min(), values.max())
    if src_hi == src_lo:
        return np.full_like(values, (lo + hi) / 2)
    return lo + (values - src_lo) * (hi - lo) / (src_hi - src_lo)

def _corr(x, y) -> float:
    return float(np.corrcoef(x, y)[0, 1])

def _fmt(value: float) -> str:
    """Readable number for chart labels: 12,345 / 50 / 41.2 / 0.53."""
    size = abs(value)
    if size >= 100 or float(value).is_integer():
        return f"{value:,.0f}"
    if size >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"

def _comma_formatter():
    return FuncFormatter(lambda v, _pos: f"{v:,.0f}")

def _is_whole_range(lo: float, hi: float) -> bool:
    """True for ranges like years (2012-2024) or weeks (0-20) that should get
    whole-number ticks instead of 2.5, 5.0, 7.5."""
    return float(lo).is_integer() and float(hi).is_integer() and 4 <= hi - lo <= 40

def _whole_number_ticks(ax) -> None:
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:.0f}"))

# ---- 4b. Chart templates
def _draw_scatter_linear(fig, spec, rng, annotate, slope, noise):
    """Straight-line relationship: positive (slope > 0), negative (< 0), or none (0)."""
    ax = _panels(fig, grid="both")[0]
    x = rng.uniform(0, 1, 60)
    y = slope * x + rng.normal(0, noise, x.size)
    x, y = _to_range(x, spec["x_range"]), _to_range(y, spec["y_range"])
    _scatter(ax, x, y)
    _axis_labels(ax, spec)
    if annotate:
        _note(ax, f"Correlation r = {_corr(x, y):.2f}")

def _draw_scatter_curved(fig, spec, rng, annotate):
    """U-shaped relationship: strong pattern, but r is near 0."""
    ax = _panels(fig, grid="both")[0]
    x = rng.uniform(-1, 1, 70)
    y = x ** 2 + rng.normal(0, 0.06, x.size)
    x, y = _to_range(x, spec["x_range"]), _to_range(y, spec["y_range"])
    _scatter(ax, x, y)
    _axis_labels(ax, spec)
    if annotate:
        _fit_line(ax, x, y, CHART_THEME["orange"], "Straight-line fit")
        _note(ax, f"Correlation r = {_corr(x, y):.2f}, even though the pattern is strong")
        _legend(ax, "upper center")

def _draw_scatter_outlier(fig, spec, rng, annotate):
    """Positive trend plus one influential outlier; shows the fit with and without it."""
    ax = _panels(fig, grid="both")[0]
    x = rng.uniform(0.0, 0.8, 30)
    y = 0.9 * x + rng.normal(0, 0.05, x.size)
    x, y = np.append(x, 1.0), np.append(y, 0.02)  # The outlier: far right, far below the trend.
    x, y = _to_range(x, spec["x_range"]), _to_range(y, spec["y_range"])
    _axis_labels(ax, spec)
    if not annotate:
        _scatter(ax, x, y)
        return
    _scatter(ax, x[:-1], y[:-1])
    _scatter(ax, x[-1:], y[-1:], color=CHART_THEME["orange"])
    ax.annotate("Outlier", xy=(x[-1], y[-1]), xytext=(-14, 0), textcoords="offset points",
                ha="right", va="center", color=CHART_THEME["text"], fontsize=9)
    _fit_line(ax, x, y, CHART_THEME["orange"], "Line fit with the outlier")
    _fit_line(ax, x[:-1], y[:-1], CHART_THEME["aqua"], "Line fit without it")
    _note(ax, f"r = {_corr(x, y):.2f} with the outlier, "
              f"{_corr(x[:-1], y[:-1]):.2f} without it")
    _legend(ax, "upper left")

def _draw_strength_vs_slope(fig, spec, rng, annotate):
    """Two panels on the same scale: steep-but-noisy vs. shallow-but-tight."""
    panels = _panels(fig, count=2, grid="both", sharey=True)
    x1, x2 = rng.uniform(0, 1, 40), rng.uniform(0, 1, 40)
    y1 = 2.0 * x1 + rng.normal(0, 0.75, x1.size)   # steep slope, weak relationship
    y2 = 0.5 * x2 + rng.normal(0, 0.03, x2.size)   # shallow slope, strong relationship
    # Both panels use ONE mapping so their slopes stay comparable.
    y_source = (min(y1.min(), y2.min()), max(y1.max(), y2.max()))
    data = [(_to_range(x1, spec["x_range"], (0, 1)), _to_range(y1, spec["y_range"], y_source)),
            (_to_range(x2, spec["x_range"], (0, 1)), _to_range(y2, spec["y_range"], y_source))]
    titles = ["Steeper slope, weaker relationship", "Shallower slope, stronger relationship"]
    for i, (ax, (x, y)) in enumerate(zip(panels, data)):
        _scatter(ax, x, y)
        _axis_labels(ax, spec, y=(i == 0))
        if annotate:
            slope = _fit_line(ax, x, y, CHART_THEME["orange"], None)
            _panel_title(ax, f"{titles[i]}\nr = {_corr(x, y):.2f}, slope = {_fmt(slope)}")
        else:
            _panel_title(ax, f"Chart {'AB'[i]}")

def _draw_lurking_variable(fig, spec, rng, annotate):
    """Two variables rise together because a third variable (dot color) drives both."""
    ax = _panels(fig, grid="both")[0]
    z = rng.uniform(0, 1, 60)
    x = z + rng.normal(0, 0.09, z.size)
    y = z + rng.normal(0, 0.09, z.size)
    x, y = _to_range(x, spec["x_range"]), _to_range(y, spec["y_range"])
    dots = ax.scatter(x, y, c=z, cmap=_ramp_cmap(), s=36, edgecolors=CHART_THEME["surface"],
                      linewidths=1.0, zorder=3)
    scale = fig.colorbar(dots, ax=ax, ticks=[z.min(), z.max()], fraction=0.05, pad=0.02)
    scale.ax.set_yticklabels(["Low", "High"])
    third = spec["categories"][0] if spec["categories"] else "Third variable"
    scale.set_label(third, color=CHART_THEME["text"], fontsize=10)
    scale.outline.set_visible(False)
    scale.ax.tick_params(colors=CHART_THEME["muted"], labelsize=9, length=0)
    _axis_labels(ax, spec)
    if annotate:
        _note(ax, f"r = {_corr(x, y):.2f}. Color shows {third.lower()}, which drives both.")

def _draw_histogram(fig, spec, rng, annotate, shape):
    """Distribution shapes: "right" skew, "left" skew, "symmetric", or "bimodal"."""
    ax = _panels(fig, grid="y")[0]
    if shape == "right":
        values = rng.gamma(2.0, 1.0, 400)
    elif shape == "left":
        values = -rng.gamma(2.0, 1.0, 400)
    elif shape == "bimodal":
        values = np.concatenate([rng.normal(-1.6, 0.55, 200), rng.normal(1.6, 0.55, 200)])
    else:
        values = rng.normal(0, 1, 400)
    values = _to_range(values, spec["x_range"])
    counts, _edges, _bars = ax.hist(values, bins=20, color=CHART_THEME["blue"],
                                    edgecolor=CHART_THEME["surface"], linewidth=1.0, zorder=2)
    ax.set_ylim(0, counts.max() * 1.3)  # Headroom so the legend does not cover bars.
    _axis_labels(ax, spec)
    if annotate:
        mean, median = float(np.mean(values)), float(np.median(values))
        ax.axvline(mean, color=CHART_THEME["orange"], linewidth=2, zorder=3,
                   label=f"Mean = {_fmt(mean)}")
        ax.axvline(median, color=CHART_THEME["aqua"], linewidth=2, zorder=3,
                   label=f"Median = {_fmt(median)}")
        _legend(ax, "upper left" if shape == "left" else "upper right")

def _draw_boxplot_groups(fig, spec, rng, annotate):
    """Side-by-side boxplots for 2-4 groups, with one clear outlier in the last group."""
    ax = _panels(fig, grid="y")[0]
    names = spec["categories"]
    centers = np.linspace(0, 1.0, len(names)) + rng.normal(0, 0.1, len(names))
    groups = [rng.normal(center, 0.3, 40) for center in centers]
    groups[-1] = np.append(groups[-1], centers[-1] + 1.6)
    everything = np.concatenate(groups)
    source = (everything.min(), everything.max())
    groups = [_to_range(g, spec["y_range"], source) for g in groups]
    t = CHART_THEME
    ax.boxplot(groups, widths=0.45, patch_artist=True,
               boxprops={"facecolor": to_rgba(t["blue"], 0.18), "edgecolor": t["blue"],
                         "linewidth": 1.5},
               medianprops={"color": t["orange"], "linewidth": 2},
               whiskerprops={"color": t["muted"], "linewidth": 1.2},
               capprops={"color": t["muted"], "linewidth": 1.2},
               flierprops={"marker": "o", "markersize": 7, "markerfacecolor": t["orange"],
                           "markeredgecolor": t["surface"], "markeredgewidth": 1})
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names)
    ax.margins(y=0.12)
    _axis_labels(ax, spec)
    if annotate:
        _legend(ax, "upper left", handles=[
            Line2D([], [], color=t["orange"], linewidth=2, label="Median"),
            Line2D([], [], linestyle="none", marker="o", markersize=7,
                   markerfacecolor=t["orange"], markeredgecolor=t["surface"],
                   label="Outlier (more than 1.5 × IQR from the box)"),
        ])

def _draw_bar_counts(fig, spec, rng, annotate):
    """Counts for 3-6 categories, value printed on each bar."""
    ax = _panels(fig, grid="y")[0]
    names = spec["categories"]
    counts = rng.integers(8, 60, len(names))
    positions = np.arange(len(names))
    ax.bar(positions, counts, width=0.55, color=CHART_THEME["blue"], zorder=2)
    ax.set_xticks(positions)
    ax.set_xticklabels(names)
    ax.set_ylim(0, counts.max() * 1.18)
    for position, count in zip(positions, counts):
        ax.annotate(f"{count}", (position, count), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", color=CHART_THEME["text"], fontsize=9)
    _axis_labels(ax, spec)

def _draw_line_trend(fig, spec, rng, annotate):
    """A value rising over time with short-term ups and downs."""
    ax = _panels(fig, grid="y")[0]
    lo, hi = spec["x_range"]
    whole_steps = _is_whole_range(lo, hi)
    n = int(hi - lo) + 1 if whole_steps else 20
    x = np.linspace(lo, hi, n)
    y = _to_range(np.linspace(0, 1, n) + rng.normal(0, 0.07, n), spec["y_range"])
    t = CHART_THEME
    ax.plot(x, y, color=t["blue"], linewidth=2, marker="o", markersize=5,
            markerfacecolor=t["blue"], markeredgecolor=t["surface"], markeredgewidth=1,
            solid_capstyle="round", solid_joinstyle="round", zorder=3)
    if whole_steps:
        _whole_number_ticks(ax)
    _axis_labels(ax, spec)
    if annotate:  # Label only the endpoint; the axis carries the rest.
        ax.annotate(_fmt(y[-1]), (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                    va="center", color=t["text"], fontsize=9)

def _draw_axis_not_zero(fig, spec, rng, annotate):
    """The same two bars drawn twice: y-axis from zero vs. a cut-off y-axis."""
    full, cut = _panels(fig, count=2, grid="y")
    top = spec["y_range"][1] if spec["y_range"][1] > 0 else 100.0
    values = np.array([0.50 * top, 0.53 * top])  # Only a 6% difference.
    # Cut the axis just below the shorter bar, at a round number (e.g. 48 on a 0-100 scale).
    step = 10 ** math.floor(math.log10(0.01 * top))
    bottom = math.floor((values[0] - 0.012 * top) / step) * step
    names = spec["categories"]
    for i, ax in enumerate((full, cut)):
        ax.bar([0, 1], values, width=0.5, color=CHART_THEME["blue"], zorder=2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(names)
        for position, value in enumerate(values):
            ax.annotate(_fmt(value), (position, value), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom",
                        color=CHART_THEME["text"], fontsize=9)
        _axis_labels(ax, spec, y=True)
    full.set_ylim(0, values.max() * 1.15)
    cut.set_ylim(bottom, values.max() + 0.008 * top)
    if annotate:
        _panel_title(full, "Y-axis starts at 0")
        _panel_title(cut, f"Y-axis starts at {_fmt(bottom)}: the gap looks much bigger")
    else:
        _panel_title(full, "Chart A")
        _panel_title(cut, "Chart B")

def _draw_log_scale(fig, spec, rng, annotate):
    """The same fast growth on a linear y-axis and on a log-scale y-axis."""
    linear, logged = _panels(fig, count=2, grid="y")
    steps = np.arange(21)
    x = np.linspace(spec["x_range"][0], spec["x_range"][1], steps.size)
    y = 5 * 1.5 ** steps * np.exp(rng.normal(0, 0.05, steps.size))  # Grows 50% per step.
    t = CHART_THEME
    for ax in (linear, logged):
        ax.plot(x, y, color=t["blue"], linewidth=2, marker="o", markersize=4.5,
                markerfacecolor=t["blue"], markeredgecolor=t["surface"], markeredgewidth=1,
                zorder=3)
        if _is_whole_range(*spec["x_range"]):
            _whole_number_ticks(ax)
        _axis_labels(ax, spec)
    linear.yaxis.set_major_formatter(_comma_formatter())
    logged.set_yscale("log")
    logged.yaxis.set_major_formatter(_comma_formatter())   # 10, 100, 1,000 (not 10^2)
    logged.yaxis.set_minor_formatter(NullFormatter())
    if annotate:
        _panel_title(linear, "Linear y-axis: early growth looks flat")
        _panel_title(logged, "Log-scale y-axis: each gridline is 10× the one below")
    else:
        _panel_title(linear, "Chart A")
        _panel_title(logged, "Chart B")

def _draw_residuals(fig, spec, rng, annotate, curved):
    """Residuals vs. fitted values: random scatter (good fit) or a curve (missed pattern)."""
    ax = _panels(fig, grid="y")[0]
    fitted = rng.uniform(0, 1, 80)
    if curved:
        residuals = 6 * (fitted - 0.5) ** 2 - 0.5 + rng.normal(0, 0.12, fitted.size)
    else:
        residuals = rng.normal(0, 0.5, fitted.size)
    fitted = _to_range(fitted, spec["x_range"])
    ax.axhline(0, color=CHART_THEME["muted"], linewidth=1.2, zorder=2)  # Residual = 0 line.
    _scatter(ax, fitted, residuals)
    limit = float(np.abs(residuals).max()) * 1.25
    ax.set_ylim(-limit, limit)
    _axis_labels(ax, spec)
    if not annotate:
        return
    if curved:
        coefficients = np.polyfit(fitted, residuals, 2)
        xs = np.linspace(fitted.min(), fitted.max(), 80)
        ax.plot(xs, np.polyval(coefficients, xs), color=CHART_THEME["orange"], linewidth=2,
                zorder=4, label="Curved pattern left in the residuals")
        _legend(ax, "upper center")
        _note(ax, "A pattern means the straight-line model is missing something")
    else:
        _note(ax, "No pattern: points scatter evenly above and below 0")

def _draw_confusion_matrix(fig, spec, rng, annotate):
    """2x2 confusion matrix (rows = actual class, columns = predicted class)."""
    ax = fig.subplots()
    _style_axes(ax, grid=None)
    names = spec["categories"]
    tn, fp = int(rng.integers(40, 60)), int(rng.integers(4, 14))
    fn, tp = int(rng.integers(4, 14)), int(rng.integers(30, 50))
    matrix = np.array([[tn, fp], [fn, tp]])
    cmap = _ramp_cmap()
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=matrix.max())
    for (row, col), count in np.ndenumerate(matrix):
        ax.text(col, row, str(count), ha="center", va="center", fontsize=15,
                fontweight="semibold", color=_ink_on(cmap(count / matrix.max())))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(names)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(names)
    # A thin gap in the background color between cells (instead of borders).
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color=CHART_THEME["surface"], linewidth=3, solid_capstyle="butt")
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _axis_labels(ax, spec)
    if annotate:
        total = int(matrix.sum())
        _note(ax, f"Accuracy = ({tn} + {tp}) / {total} = {(tn + tp) / total:.0%}")

# ---- 4c. Template registry
ILLUSTRATIONS = {
    "scatter_positive": {
        "description": "Scatterplot with a strong positive straight-line relationship.",
        "draw": partial(_draw_scatter_linear, slope=1.0, noise=0.1),
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Hours studied vs. exam score", "x_label": "Hours studied",
                     "y_label": "Exam score", "x_range": (0, 10), "y_range": (40, 100)},
    },
    "scatter_negative": {
        "description": "Scatterplot with a strong negative straight-line relationship.",
        "draw": partial(_draw_scatter_linear, slope=-1.0, noise=0.1),
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Screen time vs. sleep", "x_label": "Daily screen time (hours)",
                     "y_label": "Sleep (hours)", "x_range": (1, 10), "y_range": (4, 9)},
    },
    "scatter_no_relationship": {
        "description": "Scatterplot with no clear relationship (correlation near 0).",
        "draw": partial(_draw_scatter_linear, slope=0.0, noise=0.3),
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Shoe size vs. exam score", "x_label": "Shoe size",
                     "y_label": "Exam score", "x_range": (5, 13), "y_range": (40, 100)},
    },
    "scatter_curved": {
        "description": "Scatterplot with a strong curved (U-shaped) relationship whose "
                       "correlation r is near 0, showing r only measures straight-line patterns.",
        "draw": _draw_scatter_curved,
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Outdoor temperature vs. energy use",
                     "x_label": "Outdoor temperature (°F)",
                     "y_label": "Heating and cooling energy (kWh)",
                     "x_range": (20, 100), "y_range": (5, 40)},
    },
    "scatter_with_outlier": {
        "description": "Scatterplot with a positive trend and one outlier, with fitted lines "
                       "with and without the outlier, showing how one point changes the fit.",
        "draw": _draw_scatter_outlier,
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Hours studied vs. exam score, with one unusual student",
                     "x_label": "Hours studied", "y_label": "Exam score",
                     "x_range": (0, 10), "y_range": (40, 100)},
    },
    "strength_vs_slope": {
        "description": "Two scatterplots on the same scale: a steep but noisy relationship and "
                       "a shallow but tight one, showing correlation strength is not the slope.",
        "draw": _draw_strength_vs_slope,
        "size": SIZE_TWO_PANELS, "categories": (0, 0),
        "defaults": {"title": "Strength and slope are different things",
                     "x_label": "Advertising spend ($1,000s)", "y_label": "Sales ($1,000s)",
                     "x_range": (0, 10), "y_range": (0, 50)},
    },
    "lurking_variable": {
        "description": "Scatterplot where two variables rise together because a third "
                       "variable (shown by dot color) drives both: correlation is not "
                       "causation. Put the third variable's name in categories.",
        "draw": _draw_lurking_variable,
        "size": SIZE_ONE_PANEL, "categories": (1, 1),
        "defaults": {"title": "Ice cream sales vs. sunburn cases",
                     "x_label": "Ice cream sales per day", "y_label": "Sunburn cases per day",
                     "x_range": (50, 400), "y_range": (0, 40),
                     "categories": ["Daily temperature"]},
    },
    "histogram_right_skewed": {
        "description": "Right-skewed histogram (long tail to the right) with the mean and "
                       "median marked; the mean is pulled toward the tail.",
        "draw": partial(_draw_histogram, shape="right"),
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Household income", "x_label": "Household income ($1,000s)",
                     "y_label": "Number of households", "x_range": (10, 250)},
    },
    "histogram_left_skewed": {
        "description": "Left-skewed histogram (long tail to the left) with the mean and "
                       "median marked.",
        "draw": partial(_draw_histogram, shape="left"),
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Scores on an easy quiz", "x_label": "Quiz score",
                     "y_label": "Number of students", "x_range": (20, 100)},
    },
    "histogram_symmetric": {
        "description": "Roughly symmetric, bell-shaped histogram with the mean and median "
                       "marked (they are close together).",
        "draw": partial(_draw_histogram, shape="symmetric"),
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Adult heights", "x_label": "Height (cm)",
                     "y_label": "Number of adults", "x_range": (150, 195)},
    },
    "histogram_bimodal": {
        "description": "Histogram with two peaks (bimodal), with the mean and median marked; "
                       "the center falls between the peaks.",
        "draw": partial(_draw_histogram, shape="bimodal"),
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Commute times for walkers and drivers",
                     "x_label": "Commute time (minutes)", "y_label": "Number of students",
                     "x_range": (5, 70)},
    },
    "boxplot_groups": {
        "description": "Side-by-side boxplots comparing a numeric variable across 2-4 groups, "
                       "including an outlier. Put the group names in categories.",
        "draw": _draw_boxplot_groups,
        "size": SIZE_ONE_PANEL, "categories": (2, 4),
        "defaults": {"title": "Exam scores by section", "x_label": "Section",
                     "y_label": "Exam score", "y_range": (40, 100),
                     "categories": ["Section A", "Section B", "Section C"]},
    },
    "bar_counts": {
        "description": "Bar chart of counts for 3-6 categories. Put the category names in "
                       "categories.",
        "draw": _draw_bar_counts,
        "size": SIZE_ONE_PANEL, "categories": (3, 6),
        "defaults": {"title": "How students get to campus", "x_label": "Travel mode",
                     "y_label": "Number of students",
                     "categories": ["Bus", "Car", "Bike", "Walk"]},
    },
    "line_trend": {
        "description": "Line chart of a value increasing over time with short-term ups and "
                       "downs (trend vs. noise).",
        "draw": _draw_line_trend,
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Website visits per year", "x_label": "Year",
                     "y_label": "Visits (thousands)", "x_range": (2012, 2024),
                     "y_range": (20, 120)},
    },
    "axis_not_starting_at_zero": {
        "description": "The same two bars drawn twice: a y-axis starting at 0 vs. a cut-off "
                       "y-axis that makes a small difference look huge. Put the two bar "
                       "names in categories.",
        "draw": _draw_axis_not_zero,
        "size": SIZE_TWO_PANELS, "categories": (2, 2),
        "defaults": {"title": "Customer satisfaction by brand", "x_label": "Brand",
                     "y_label": "Satisfaction score", "y_range": (0, 100),
                     "categories": ["Brand A", "Brand B"]},
    },
    "log_scale": {
        "description": "The same fast (exponential) growth drawn on a linear y-axis and on a "
                       "log-scale y-axis.",
        "draw": _draw_log_scale,
        "size": SIZE_TWO_PANELS, "categories": (0, 0),
        "defaults": {"title": "App users over time", "x_label": "Week",
                     "y_label": "Number of users", "x_range": (0, 20)},
    },
    "residuals_random": {
        "description": "Residual plot with residuals scattered randomly around 0: the linear "
                       "model fits well.",
        "draw": partial(_draw_residuals, curved=False),
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Residuals vs. fitted values", "x_label": "Fitted value",
                     "y_label": "Residual", "x_range": (40, 100)},
    },
    "residuals_pattern": {
        "description": "Residual plot with a curved pattern: the linear model misses a "
                       "non-linear trend.",
        "draw": partial(_draw_residuals, curved=True),
        "size": SIZE_ONE_PANEL, "categories": (0, 0),
        "defaults": {"title": "Residuals vs. fitted values", "x_label": "Fitted value",
                     "y_label": "Residual", "x_range": (40, 100)},
    },
    "confusion_matrix": {
        "description": "2x2 confusion matrix of actual vs. predicted classes with counts. Put "
                       "the two class names in categories (negative class first).",
        "draw": _draw_confusion_matrix,
        "size": SIZE_SQUARE, "categories": (2, 2),
        "defaults": {"title": "Spam filter results", "x_label": "Predicted class",
                     "y_label": "Actual class", "categories": ["Not spam", "Spam"]},
    },
}

# Templates whose x or y axis is not set by the planner's range.
_FIXED_X = {"bar_counts", "boxplot_groups", "axis_not_starting_at_zero", "confusion_matrix"}
_FIXED_Y = {"histogram_right_skewed", "histogram_left_skewed", "histogram_symmetric",
            "histogram_bimodal", "bar_counts", "log_scale", "residuals_random",
            "residuals_pattern", "confusion_matrix"}

# ---- 4d. Cleaning a spec
def _clean_text(value, limit: int) -> str | None:
    """Trim whitespace and cap the length of a model-provided label."""
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if len(text) > limit:
        text = text[:limit - 1].rstrip() + "…"
    return text or None

def _clean_range(value) -> tuple | None:
    """Accept {"min": a, "max": b} or [a, b]; return (a, b) only if it is usable."""
    if isinstance(value, dict):
        value = (value.get("min"), value.get("max"))
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        lo, hi = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi or max(abs(lo), abs(hi)) > 1e9:
        return None
    return lo, hi

def _clean_categories(values, limits: tuple) -> list | None:
    """Keep unique, short category names; None if there are too few for the template."""
    low, high = limits
    if high == 0:
        return []
    names, seen = [], set()
    for value in values or []:
        name = _clean_text(value, 24)
        if name and name.lower() not in seen:
            seen.add(name.lower())
            names.append(name)
    names = names[:high]
    return names if len(names) >= low else None

def normalize_spec(spec: dict, mode: str | None = None) -> dict:
    """Turn a (possibly partial) spec into exactly what the drawing code needs.
    Input:
        spec: {"template": <key of ILLUSTRATIONS>, plus optional "title",
               "x_label", "y_label", "x_range", "y_range", "categories", "caption"}.
               Only "template" is required; defaults fill the rest.
        mode: the coach's response format. "Practice question" replaces the
              title and caption with neutral text.
    Output:
        {"template", "title", "x_label", "y_label", "x_range": (lo, hi),
         "y_range": (lo, hi), "categories": [str], "caption"}
    Raises:
        ValueError for an unknown template."""
    spec = spec or {}
    template = spec.get("template")
    if template not in ILLUSTRATIONS:
        raise ValueError(f"Unknown chart template: {template!r}")
    entry = ILLUSTRATIONS[template]
    defaults = entry["defaults"]

    clean = {"template": template,
             "title": _clean_text(spec.get("title"), 80) or defaults["title"],
             "caption": _clean_text(spec.get("caption"), 240) or entry["description"]}
    for axis, fixed in (("x", _FIXED_X), ("y", _FIXED_Y)):
        label = _clean_text(spec.get(f"{axis}_label"), 50)
        value_range = None if template in fixed else _clean_range(spec.get(f"{axis}_range"))
        default_range = defaults.get(f"{axis}_range", (0.0, 100.0))
        if label and label != defaults.get(f"{axis}_label") and value_range is None:
            # A new label with no range: the default range belongs to the default
            # label (e.g. hours 0-10), so use a neutral 0-100 scale instead.
            value_range = default_range if template in fixed else (0.0, 100.0)
        clean[f"{axis}_label"] = label or defaults.get(f"{axis}_label")
        clean[f"{axis}_range"] = value_range or default_range
    clean["categories"] = (_clean_categories(spec.get("categories"), entry["categories"])
                           or list(defaults.get("categories", [])))

    if mode == PRACTICE_MODE:
        clean["title"], clean["caption"] = PRACTICE_TITLE, PRACTICE_CAPTION
    return clean

# ---- 4e. Drawing
def _seed_for(spec: dict) -> int:
    """Same template and labels -> same made-up data, so a chart does not change
    between reruns of the page."""
    text = json.dumps([spec["template"], spec["x_label"], spec["y_label"], spec["categories"]])
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)

def render_illustration(spec: dict, mode: str | None = None) -> bytes:
    """Draw an example chart locally (no API call) and return PNG bytes.
    Input:  a spec (see normalize_spec; {"template": "histogram_right_skewed"}
            alone is enough) and the coach's response format.
    Output: PNG bytes for st.image.
    Raises: ValueError for an unknown template."""
    spec = normalize_spec(spec, mode)
    entry = ILLUSTRATIONS[spec["template"]]
    t = CHART_THEME


 # Figure() is used directly instead of matplotlib.pyplot: pyplot keeps global
    # state that is not safe when several Streamlit sessions draw at once.
    fig = Figure(figsize=entry["size"], dpi=CHART_DPI, facecolor=t["surface"],
                 layout="constrained")
    rng = np.random.default_rng(_seed_for(spec))
    entry["draw"](fig, spec, rng, annotate=(mode != PRACTICE_MODE))

    fig.suptitle(spec["title"], x=0.01, ha="left", fontsize=13, fontweight="semibold",
                 color=t["text"])
    fig.text(0.01, 0.0, FOOTNOTE, ha="left", va="top", fontsize=8.5, color=t["muted"])
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", facecolor=t["surface"], bbox_inches="tight",
                pad_inches=0.2)
    return buffer.getvalue()

# ---- 4f. Planning (the only API call in Part 4)
_NULLABLE_STRING = {"type": ["string", "null"]}
_NULLABLE_RANGE = {"anyOf": [
    {"type": "object", "additionalProperties": False,
     "properties": {"min": {"type": "number"}, "max": {"type": "number"}},
     "required": ["min", "max"]},
    {"type": "null"},
]}

# JSON schema enforced by OpenAI Structured Outputs. There is deliberately no field for data values: 
# the model picks a template, the code makes the data.

ILLUSTRATION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "include_chart": {"type": "boolean"},
        "template": {"type": "string", "enum": list(ILLUSTRATIONS) + ["none"]},
        "title": {"type": "string"},
        "x_label": _NULLABLE_STRING,
        "y_label": _NULLABLE_STRING,
        "x_range": _NULLABLE_RANGE,
        "y_range": _NULLABLE_RANGE,
        "categories": {"type": "array", "items": {"type": "string"}},
        "caption": {"type": "string"},
    },
    "required": ["include_chart", "template", "title", "x_label", "y_label",
                 "x_range", "y_range", "categories", "caption"],
}

ILLUSTRATION_SYSTEM_PROMPT = """You choose example charts for an introductory data science course.
You receive a student's question and the coach's answer. Decide whether ONE simple example
chart would help the student understand the answer, and if so, choose a template and labels.
The app draws the chart from made-up data; you never provide data values.

Templates:
""" + "\n".join(f"- {name}: {entry['description']}" for name, entry in ILLUSTRATIONS.items()) + """

Rules:
- include_chart is true only when a picture of the concept clearly helps: patterns,
  distributions, comparisons, scales, residuals, or classification results. For questions
  about R syntax, error messages, definitions with nothing to picture, or anything the
  templates cannot show, set include_chart to false and template to "none".
- Pick the template that matches the concept in the coach's answer, not just the words in
  the question.
- Labels: a simple, realistic context with units where natural (for example "Hours studied"
  and "Exam score"). Do NOT reuse the title, axis labels, variable names, or numbers from the
  student's own file: the example must never look like a redrawn version of their chart.
- x_range and y_range: realistic minimum and maximum for those labels, or null.
- categories: group or class names only when the template description asks for them,
  otherwise an empty list.
- title: under 60 characters.
- caption: one sentence telling the student what to look for in the chart.
- If the response format is "Practice question", the chart is the figure for that question:
  choose the template that matches the question, and do not name the answer in the title
  or caption.
"""

def _same_label(text) -> str:
    """Normalize a label for comparison: lower case, single spaces."""
    return " ".join(text.lower().split()) if isinstance(text, str) else ""

def _student_labels(evidence_result: dict | None) -> set:
    """Normalized title, axis labels, and variable names from the student's file."""
    if not evidence_result or evidence_result.get("status") != "ok":
        return set()
    ev = evidence_result.get("evidence") or {}
    labels = [ev.get("title")] + [axis.get("label") for axis in ev.get("axes", [])]
    labels += ev.get("variables", [])
    return {_same_label(label) for label in labels if label}

def apply_illustration_safeguards(spec: dict, evidence_result: dict | None = None) -> dict:
    """Code-level checks that do not rely on the model following its prompt.
    Input:  the planner's spec and the student's evidence result (or None).
    Output: the same spec, modified in place and returned. Any title, x_label,
            or y_label that matches a label from the student's file is
            replaced: first by the template's default (with its matching
            default range), or, if the default matches too, by a generic
            label ("X variable") on a neutral 0-100 scale."""
    taken = _student_labels(evidence_result)
    if not taken:
        return spec
    defaults = ILLUSTRATIONS.get(spec.get("template"), {}).get("defaults", {})
    for field, generic in (("title", "Example chart"), ("x_label", "X variable"),
                           ("y_label", "Y variable")):
        if _same_label(spec.get(field)) not in taken:
            continue
        default_is_taken = _same_label(defaults.get(field)) in taken
        spec[field] = generic if default_is_taken else None
        if field != "title":
            # None lets normalize_spec pick the default range for the default
            # label, or a neutral 0-100 range for the generic label.
            spec[field.replace("label", "range")] = None
    return spec

def _evidence_hint(evidence_result: dict | None) -> str:
    """Short description of the student's file, so the planner knows what NOT to copy."""
    if not evidence_result or evidence_result.get("status") != "ok":
        return "No file was attached."
    ev = evidence_result["evidence"]
    axes = "; ".join(f"{a['axis']}-axis label {a['label']!r}" for a in ev["axes"] if a.get("label"))
    return (f"Chart type: {ev.get('chart_type') or ev['content_type']}. "
            f"Title: {ev.get('title')!r}. {axes or 'No readable axis labels.'} "
            f"Variables: {', '.join(ev.get('variables', [])) or 'none listed'}.")

def _illustration_result(model: str, image: bytes | None = None, spec: dict | None = None,
                         note: str | None = None, error: str | None = None) -> dict:
    return {"status": "error" if error else "ok", "error": error, "image": image,
            "spec": spec, "note": note, "model": model}

def plan_illustration(question: str, coach_response: str, mode: str,
                      assignment_type: str | None = None, evidence_result: dict | None = None,
                      client=None, model: str | None = None) -> dict:
    """Ask the model whether an example chart would help and which template to use.
    Input:  the student's question, the coach's answer text, the response format
            actually used (coach()["mode"]), the assignment type, the student's
            evidence (or None), an optional client, and an optional model.
    Output: {"status", "error", "spec": dict | None, "model"}.
            spec is None when the model decided no chart is needed."""
    model = model or get_model_name()
    client, key_error = _get_client(client)
    if key_error:
        return {"status": "error", "error": key_error, "spec": None, "model": model}

    user = (f"Response format: {mode}\n"
            f"Assignment type: {assignment_type or 'not specified'}\n\n"
            f"Student question:\n{(question or '').strip()}\n\n"
            f"Coach answer:\n{(coach_response or '').strip()}\n\n"
            f"Student's own file (do not copy its labels or numbers):\n"
            f"{_evidence_hint(evidence_result)}")
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": ILLUSTRATION_SYSTEM_PROMPT},
                      {"role": "user", "content": user}],
            response_format={"type": "json_schema",
                             "json_schema": {"name": "illustration_plan", "strict": True,
                                             "schema": ILLUSTRATION_SCHEMA}},
            max_completion_tokens=PLANNER_MAX_COMPLETION_TOKENS,
        )
    except Exception as exc:
        return {"status": "error", "error": f"OpenAI request failed: {exc}", "spec": None,
                "model": model}

    message = response.choices[0].message
    if getattr(message, "refusal", None):
        return {"status": "error", "error": f"The model declined to plan a chart: "
                                            f"{message.refusal}", "spec": None, "model": model}
    try:
        plan = json.loads(message.content)
    except (TypeError, json.JSONDecodeError):
        return {"status": "error", "error": "The model returned an incomplete chart plan.",
                "spec": None, "model": model}
    if not plan.get("include_chart") or plan.get("template") not in ILLUSTRATIONS:
        return {"status": "ok", "error": None, "spec": None, "model": model}
    return {"status": "ok", "error": None, "spec": plan, "model": model}

def create_illustration(question: str, coach_response: str, mode: str,
                        assignment_type: str | None = None,
                        evidence_result: dict | None = None,
                        client=None, model: str | None = None) -> dict:
    """Plan, check, and draw an example chart for a coach answer.
    Input:
        question:        the student's question.
        coach_response:  coach()["response"].
        mode:            coach()["mode"] (the format actually used; graded work
                         is already forced to "Guided hint" there).
        assignment_type: "Practice" or "Graded work".
        evidence_result: the chart the student attached (or None).
        client, model:   optional overrides (tests).
    Output: a dict with these keys (never raises)
        "status": "ok" or "error".
        "error":  the message to show when status is "error", else None.
        "image":  PNG bytes, or None when no chart was needed or allowed.
        "spec":   the cleaned spec that was drawn (see normalize_spec), or None.
        "note":   why there is no chart, when the student should know, else None.
        "model":  the planner model used."""
    model = model or get_model_name()
    if assignment_type == GRADED_WORK and not ILLUSTRATIONS_IN_GRADED_WORK:
        return _illustration_result(model, note="Example charts are off for graded work, "
                                                "so they cannot give away an answer.")

    plan = plan_illustration(question, coach_response, mode, assignment_type,
                             evidence_result, client=client, model=model)
    if plan["status"] != "ok":
        return _illustration_result(model, error=plan["error"])
    if plan["spec"] is None:
        return _illustration_result(model)  # No chart needed; nothing to show.

    spec = apply_illustration_safeguards(plan["spec"], evidence_result)
    try:
        image = render_illustration(spec, mode)
    except Exception as exc:  # A drawing bug should never break the coach answer.
        return _illustration_result(model, error=f"The example chart could not be drawn: {exc}")
    return _illustration_result(model, image=image, spec=normalize_spec(spec, mode))

# ===========================================================================
# PART 5 - IMAGE EXPLANATIONS (uploaded files and course images)
# ===========================================================================
COURSE_IMAGE_EXTENSIONS = set(SUPPORTED_EXTENSIONS)  # png, jpg, jpeg, pdf
COURSE_IMAGE_MAX_COMPLETION_TOKENS = 6000            # Room for reasoning tokens.

COURSE_IMAGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "image_type": {"type": "string",
                       "enum": ["chart", "diagram", "slide", "table", "formula",
                                "code_or_output", "photo", "other", "unreadable"]},
        "title": _NULLABLE_STRING,
        "visible_text": {"type": "array", "items": {"type": "string"}},
        "elements": {"type": "array", "items": {"type": "string"}},
        "key_points": {"type": "array", "items": {"type": "string"}},
        "unreadable_elements": {"type": "array", "items": {"type": "string"}},
        "overall_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "summary": {"type": "string"},
    },
    "required": ["image_type", "title", "visible_text", "elements", "key_points",
                 "unreadable_elements", "overall_confidence", "summary"],
}

COURSE_IMAGE_SYSTEM_PROMPT = """You read images from an introductory data science course: lecture
slides, diagrams, charts, tables, formulas, code or R output, and photos of notes or whiteboards.
Record ONLY what is visible. Another component will explain the image to a student using only
your notes, so accuracy matters more than completeness.

Rules:
- visible_text: copy text exactly as printed, one item per label, line, or table row. Only text
  you can read with certainty, character by character. If any character is uncertain, leave the
  item out and describe it in unreadable_elements instead.
- elements: the main visual parts and how they relate, e.g. "arrow from 'Raw data' to
  'Cleaning'", "x-axis labeled 'Year'", "table with columns 'Model' and 'RMSE'".
- key_points: what the image presents, stated only from visible content, e.g. "the boxplot for
  group B has the highest median". Do not add outside knowledge, definitions, or numbers that
  are not shown.
- Never invent or infer a title, label, or number. Use null or an empty list when not shown.
- If the image is too unclear to read, set image_type to "unreadable" and overall_confidence
  to "low".
- overall_confidence reflects how reliably the visible content could be read.
- summary: 2-4 neutral sentences describing what the image shows."""

def _page_data_url(image) -> str:
    """Downscale (same limit as review_chatbot.py) and encode a page as a base64 PNG data URL."""
    image = image.copy()
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

def _course_image_messages(pages, quality_checks, pdf_text, filename, source_label) -> list:
    """System prompt + one user message with context text and every page image."""
    context = [f"File: {filename} ({source_label}). Pages provided: {len(pages)}."]
    for check in quality_checks:
        context.append(f"Page {check['page']}: {check['width']}x{check['height']} px; automatic "
                       f"quality flags: {', '.join(check['flags']) or 'none'}.")
        if check["flags"]:
            context.append(f"Page {check['page']} was flagged as degraded. Record small text as "
                           "unreadable unless every character is clear.")
    if pdf_text:  # The PDF text layer gives exact characters.
        context.append("Text embedded in the PDF (use it to read text exactly):\n" + pdf_text[:6000])
    context.append("Describe the image according to the schema.")
    content = [{"type": "text", "text": "\n".join(context)}]
    content += [{"type": "image_url", "image_url": {"url": _page_data_url(page), "detail": "high"}}
                for page in pages]
    return [{"role": "system", "content": COURSE_IMAGE_SYSTEM_PROMPT},
            {"role": "user", "content": content}]

_PLACEHOLDER_TEXT = {"", "?", "illegible", "unreadable", "unknown", "not readable", "n/a"}

def apply_course_image_safeguards(description: dict, quality_checks: list) -> dict:
    """Code-level checks that do not rely on the model following its prompt.
    Input:  the model's description and the local quality checks.
    Output: the same description, modified in place and returned:
        - placeholder text such as "illegible" is dropped from visible_text;
        - if any page was flagged "possibly_blurry" or "low_resolution",
          overall_confidence becomes "low";
        - if any page was flagged "possibly_blurry", the title and all
          visible_text move to unreadable_elements marked "unverified", and
          the summary starts with a warning. Elements and key points are kept.
    These match review_chatbot.apply_quality_safeguards."""
  
    description["visible_text"] = [text for text in description["visible_text"]
                                   if text.strip().lower() not in _PLACEHOLDER_TEXT]
    flags = {flag for check in quality_checks for flag in check["flags"]}
    if flags:
        description["overall_confidence"] = "low"
    if "possibly_blurry" in flags:
        unverified = description["unreadable_elements"]
        if description["title"]:
            unverified.append(f"title: possibly '{description['title']}' (unverified, image blurry)")
            description["title"] = None
        unverified += [f"text: possibly '{text}' (unverified, image blurry)"
                       for text in description["visible_text"]]
        description["visible_text"] = []
        description["summary"] = ("The image is blurry, so any text or numbers mentioned here "
                                  "could not be verified. " + description["summary"])
    return description

def describe_course_image(file_bytes: bytes, filename: str, mime_type: str | None = None,
                          source_label: str = "Course material", client=None,
                          model: str | None = None) -> dict:
    """Read a course image into structured notes for the coach.
    Input:
        file_bytes:   raw bytes of the upload (uploaded_file.getvalue()).
        filename:     original file name; its extension decides the file type.
        mime_type:    optional MIME type (uploaded_file.type).
        source_label: where it came from, e.g. "Personal notes".
        client:       optional OpenAI client (used by tests).
        model:        optional model override; defaults to get_model_name().
    Output: a dict with these keys (never raises)
        "status": "ok" or "error".
        "error":  the message to show when status is "error", else None.
        "source": {"filename", "label", "file_kind" ("image", "pdf", or None),
                   "pages_analyzed", "pdf_text"}.
        "local_quality_checks": one blur/resolution check per page, in the same
                   format as review_chatbot.py.
        "description": None on error, else the fields of COURSE_IMAGE_SCHEMA:
                   image_type, title, visible_text, elements, key_points,
                   unreadable_elements, overall_confidence, summary.
        "file_key": the SHA-256 of the file.
        "model":  the vision model used."""
                            
    model = model or get_model_name()
    digest = file_key(file_bytes) if file_bytes else None

    def failed(message: str) -> dict:
        return {"status": "error", "error": message,
                "source": {"filename": filename, "label": source_label, "file_kind": None,
                           "pages_analyzed": 0, "pdf_text": None},
                "local_quality_checks": [], "description": None, "file_key": digest,
                "model": model}

    # 1. Open the file and run the local blur / resolution check (no API call).
    try:
        pages, file_kind, pdf_text = load_pages(file_bytes, filename, mime_type)
    except ValueError as exc:  # Unsupported, empty, or corrupt file.
        return failed(str(exc))
    quality_checks = [{"page": i, **check_image_quality(page)}
                      for i, page in enumerate(pages, start=1)]

    # 2. Ask the vision model for a description that fits COURSE_IMAGE_SCHEMA.
    client, key_error = _get_client(client)
    if key_error:
        return failed(key_error)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=_course_image_messages(pages, quality_checks, pdf_text, filename,
                                            source_label),
            response_format={"type": "json_schema",
                             "json_schema": {"name": "course_image_description", "strict": True,
                                             "schema": COURSE_IMAGE_SCHEMA}},
            max_completion_tokens=COURSE_IMAGE_MAX_COMPLETION_TOKENS,
        )
    except Exception as exc:
        return failed(f"OpenAI request failed: {exc}")
    message = response.choices[0].message
    if getattr(message, "refusal", None):
        return failed(f"The model declined to read this image: {message.refusal}")
    try:
        description = json.loads(message.content)
    except (TypeError, json.JSONDecodeError):
        return failed("The model returned an incomplete response. Please try again.")

    # 3. Code-level safeguards, then the full result.
    apply_course_image_safeguards(description, quality_checks)
    return {"status": "ok", "error": None,
            "source": {"filename": filename, "label": source_label, "file_kind": file_kind,
                       "pages_analyzed": len(pages), "pdf_text": pdf_text},
            "local_quality_checks": quality_checks, "description": description,
            "file_key": digest, "model": model}

def course_image_brief(result: dict | None) -> str:
    """One-line description for the UI, e.g. 'diagram "Data pipeline", high confidence'."""
    if not result or result.get("status") != "ok":
        return "could not be read"
    d = result["description"]
    title = f' "{d["title"]}"' if d.get("title") else ""
    return f"{d['image_type'].replace('_', ' ')}{title}, {d['overall_confidence']} confidence"

def course_image_to_text(result: dict) -> str:
    """Render a course image result as plain text for the coach's prompt."""
    if not result or result.get("status") != "ok":
        return f"Course image unavailable: {(result or {}).get('error')}"
    d, source = result["description"], result["source"]
    lines = [f"Image type: {d['image_type']}", f"Title: {d['title'] or 'none visible'}"]
    sections = [("Text in the image (exact)", d["visible_text"]),
                ("Visual elements", d["elements"]),
                ("What the image shows", d["key_points"]),
                ("Unreadable or unverified (do not state these)", d["unreadable_elements"])]
    for heading, items in sections:
        if items:
            lines.append(f"{heading}:")
            lines.extend(f"  - {item}" for item in items)
    lines.append(f"Confidence: {d['overall_confidence']}")
    lines.append(f"Summary: {d['summary']}")
    if source.get("pdf_text"):
        lines.append("PDF text layer (exact):\n" + source["pdf_text"][:3000])
    return "\n".join(lines)

def course_image_context(result: dict) -> dict:
    """Format a course image for coach(course_context=[...]). The source name is
    what the coach cites in its "Source:" line."""
    source = result["source"]
    return {"source": f"{source['label']}: {source['filename']}",
            "text": course_image_to_text(result)}

# Explanation requests. "Written explanation" gives numbered steps; coach()
# replaces it with a guided hint for graded work.
EXPLAIN_MODE = "Written explanation"
EXPLAIN_QUESTIONS = {
    "upload": ("Explain what my file shows: what kind of chart or output it is, how to read it, "
               "and the main pattern or result. Point to specific parts of my file."),
    "course": ("Explain this course image: what it shows, how to read it, and the main data "
               "science idea it teaches. Point to specific parts of the image."),
    "both": ("Explain what my file shows and how to read it, then explain how the course image "
             "helps me understand my file."),
}

def _usable(result: dict | None, field: str) -> bool:
    return bool(result and result.get("status") == "ok" and result.get(field))

def explain_attachment(evidence_result: dict | None = None,
                       course_image_result: dict | None = None,
                       mode: str = EXPLAIN_MODE, assignment_type: str = "Practice",
                       review_result: dict | None = None, client=None,
                       model: str | None = None) -> dict:
    """Ask the coach to explain an uploaded file, a course image, or both.
    Input:
        evidence_result:     a student upload read by analyze_evidence /
                             analyze_chart_upload (or None).
        course_image_result: a course image read by describe_course_image (or None).
        mode:                response format; default EXPLAIN_MODE.
        assignment_type:     "Practice" or "Graded work" (graded -> hint only).
        review_result:       the Review Chatbot's evaluation of the same upload, if any.
        client, model:       optional overrides (tests).
    Output:
        the coach() result {"status", "error", "response", "mode", "model"},
        plus "request": a short label for the chat, e.g. "Explain chart.png".
        Never raises."""
    
    has_upload = _usable(evidence_result, "evidence")
    has_course = _usable(course_image_result, "description")
    if not (has_upload or has_course):
        return {"status": "error", "error": "Attach a chart or choose a course image first.",
                "response": None, "mode": effective_mode(mode, assignment_type),
                "model": model or get_model_name(), "request": None}

    kind = "both" if has_upload and has_course else "upload" if has_upload else "course"
    result = coach(EXPLAIN_QUESTIONS[kind], mode, assignment_type,
                   evidence_result=evidence_result if has_upload else None,
                   review_result=review_result if has_upload else None,
                   course_context=[course_image_context(course_image_result)] if has_course else None,
                   client=client, model=model)
    names = ([evidence_result["source"]["filename"]] if has_upload else []) + \
            ([course_image_result["source"]["filename"]] if has_course else [])
    result["request"] = "Explain " + " and ".join(names)
    return result

# ===========================================================================
# PART 6 - STREAMLIT UI HELPERS (called from app.py)
# ===========================================================================
COURSE_IMAGES_KEY = "course_images"              # {file_key: describe_course_image result}
COURSE_EXPLANATIONS_KEY = "course_image_explanations"  # {file_key: explain_attachment result}

def voice_input(target_key: str, label: str = "Record your question",
                key: str | None = None) -> str | None:
    """Microphone widget that puts the transcript into a text box.
    Input:
        target_key: the key of the st.text_area / st.text_input that should
                    receive the transcript. IMPORTANT: call voice_input BEFORE
                    creating that text widget in the same run, because
                    Streamlit only lets session_state change a widget's value
                    before the widget is drawn.
        label:      label shown on the recorder.
        key:        widget key for the recorder (default "<target_key>_voice").
    Output:
        the transcript for the current recording, or None (no recording, or an
        error, which is shown on the page)."""
    import streamlit as st

    key = key or f"{target_key}_voice"
    # st.audio_input needs Streamlit 1.40+. On older versions, accept an uploaded file.
    recorder = getattr(st, "audio_input", None)
    if recorder is not None:
        audio = recorder(label, key=key,
                         help="Record, then check the transcript before you submit.")
    else:
        audio = st.file_uploader(f"{label} (audio file)", key=key,
                                 type=sorted(SUPPORTED_AUDIO_EXTENSIONS))
    if audio is None:
        return None

    audio_bytes = audio.getvalue()
    digest = file_key(audio_bytes)
    state_key = f"{key}_transcript"
    stored = st.session_state.get(state_key)
    if not stored or stored["digest"] != digest:
        # New recording: transcribe it once and copy the text into the box.
        with st.spinner("Transcribing your recording..."):
            result = transcribe_audio(audio_bytes, getattr(audio, "name", None) or "recording.wav",
                                      getattr(audio, "type", None))
        stored = {"digest": digest, "result": result}
        st.session_state[state_key] = stored
        if result["status"] == "ok":
            st.session_state[target_key] = result["text"]

    result = stored["result"]
    if result["status"] != "ok":
        st.error(result["error"])
        return None
    st.caption("Transcribed into the box below. Check it and edit it before you submit.")
    return result["text"]

CHART_SOURCES = ["No chart", "Use my Review Chatbot chart", "Upload a chart"]
ILLUSTRATION_WIDTH_PX = 760

def _show_evidence_details(result: dict) -> None:
    import streamlit as st
    from review_chatbot import evidence_to_text

    with st.expander("What the coach can read from this file"):
        st.code(evidence_to_text(result), language="text")

def chart_input(key: str = "coach_chart",
                label: str = "Chart or R output for the coach (optional)") -> dict | None:
    """Let the student give the chatbot a chart: none, the one already analyzed
    on the Review Chatbot page, or a new upload.
    Input:  a widget key prefix and the label for the choice.
    Output: an analyze_chart_upload() result with status "ok" (the EVIDENCE
            CONTRACT in review_chatbot.py, plus "file_key"), ready for
            coach(evidence_result=...), or None when there is no usable chart.
            Errors are shown on the page.
    Do not call this inside an st.expander: it draws its own expander."""
    import streamlit as st

    choice = st.radio(label, CHART_SOURCES, horizontal=True, key=f"{key}_source")
    if choice == CHART_SOURCES[0]:
        return None

    if choice == CHART_SOURCES[1]:
        # app.py stores the Review Chatbot's evidence here after "Submit for review".
        result = st.session_state.get("review_evidence")
        if not result or result.get("status") != "ok":
            st.info("No chart has been analyzed on the Review Chatbot page yet. "
                    "Submit one there, or choose \"Upload a chart\".")
            return None
        st.caption(f"Using **{result['source']['filename']}**: {evidence_brief(result)}.")
        _show_evidence_details(result)
        return result

    upload = st.file_uploader("Chart or R output", type=["png", "jpg", "jpeg", "pdf"],
                              key=f"{key}_file")
    if upload is None:
        return None
    data = upload.getvalue()
    if (upload.type or "").startswith("image/"):
        st.image(data, caption=upload.name)

    digest = file_key(data)
    state_key = f"{key}_evidence"
    cached = st.session_state.get(state_key)
    if cached and cached.get("file_key") != digest:
        cached = None  # A different file was uploaded.
    if cached and cached["status"] != "ok":
        # Show the last error without calling the API again on every rerun.
        st.error(cached["error"])
        if not st.button("Try reading the file again", key=f"{key}_retry"):
            return None
        cached = None
    if cached is None:
        with st.spinner("Reading your chart..."):
            cached = analyze_chart_upload(data, upload.name, upload.type)
        st.session_state[state_key] = cached
        if cached["status"] != "ok":
            st.error(cached["error"])
            return None

    st.caption(f"Chart read: {evidence_brief(cached)}.")
    if cached["evidence"]["overall_confidence"] == "low":
        st.warning("Parts of this file were hard to read, so the coach will treat those "
                   "details as unverified. A clearer, larger image will help.")
    _show_evidence_details(cached)
    return cached

def course_image_input(key: str = "coach_course_image",
                       label: str = "Course image to discuss (optional)") -> dict | None:
    """Pick one of the course images already read on the Course Materials page.
    Input:  a widget key and label.
    Output: a describe_course_image() result (status "ok"), or None. Pass it to
            coach(course_context=[course_image_context(result)]) or to
            explain_attachment(course_image_result=...)."""
    import streamlit as st

    images = {digest: result for digest, result in st.session_state.get(COURSE_IMAGES_KEY, {}).items()
              if result.get("status") == "ok"}
    if not images:
        st.caption("To discuss a course image here, select **Explain this image** on the "
                   "Course Materials page first.")
        return None
    options = [None] + list(images)
    choice = st.selectbox(label, options, key=key, format_func=lambda digest: "None" if digest is None
                          else f"{images[digest]['source']['filename']} "
                               f"({images[digest]['source']['label']})")
    if choice is None:
        return None
    st.caption(f"Course image: {course_image_brief(images[choice])}.")
    return images[choice]

def explain_course_files(files, source_label: str, key: str = "course_files") -> None:
    """Show an "Explain this image" button for every PNG, JPG, or PDF in a list of uploads.
    Input:
        files: the list from st.file_uploader(..., accept_multiple_files=True).
        source_label: "Personal notes" or "Other files" (shown to the coach).
        key:          widget key prefix.
    On click, the file is read with describe_course_image (once per file),
    explained by the coach, and shown with a Listen button. Each read image is
    kept in st.session_state[COURSE_IMAGES_KEY] for course_image_input()."""
    import streamlit as st

    images = st.session_state.setdefault(COURSE_IMAGES_KEY, {})
    explanations = st.session_state.setdefault(COURSE_EXPLANATIONS_KEY, {})
    skipped, seen = [], set()
    for upload in files or []:
        name = upload.name or ""
        extension = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        if extension not in COURSE_IMAGE_EXTENSIONS:
            skipped.append(name)
            continue
        data = upload.getvalue()
        digest = file_key(data)
        if digest in seen:  # Same file uploaded twice: show it once (widget keys use the hash).
            continue
        seen.add(digest)
        with st.container(border=True):
            st.markdown(f"**{name}**")
            if (upload.type or "").startswith("image/"):
                st.image(data, width=360)
            if st.button("Explain this image", key=f"{key}_explain_{digest[:16]}"):
                described = images.get(digest)
                if not described or described["status"] != "ok":  # Read once; retry after errors.
                    with st.spinner("Reading the image..."):
                        described = describe_course_image(data, name, upload.type, source_label)
                    images[digest] = described
                if described["status"] == "ok":
                    with st.spinner("The coach is explaining the image..."):
                        explanations[digest] = explain_attachment(course_image_result=described)
                else:
                    explanations[digest] = {"status": "error", "error": described["error"]}

            explanation = explanations.get(digest)
            if not explanation:
                continue
            if explanation["status"] != "ok":
                st.error(explanation["error"])
                continue
            if images[digest]["description"]["overall_confidence"] == "low":
                st.warning("Parts of this image were hard to read, so the explanation leaves "
                           "them out. A clearer, larger image will help.")
            st.markdown(explanation["response"])
            listen_button(explanation["response"], key=f"{key}_listen_{digest[:16]}")
    if skipped:
        st.caption("Image explanations work for PNG, JPG, and PDF files. Not explained: "
                   + ", ".join(skipped))

def listen_button(text: str, key: str, label: str = "\U0001F50A Listen",
                  voice: str | None = None, autoplay: bool = False) -> dict | None:
    """A button that reads text aloud, then an audio player.
    Input:
        text:     what to read (Markdown is cleaned up by prepare_text_for_speech).
        key:      a unique widget key prefix for this text's place on the page.
        label:    button text.
        voice:    optional voice override.
        autoplay: create and play the audio without a click (for a "read
                  answers aloud" setting). Audio is still only created once.
    Output:
        the synthesize_speech() result once audio exists (or failed), else None."""
    import streamlit as st

    spoken, _ = prepare_text_for_speech(text or "")
    if not spoken:
        return None
    voice = voice or get_setting("OPENAI_TTS_VOICE", DEFAULT_TTS_VOICE)
    digest = file_key(f"{voice}\n{spoken}".encode("utf-8"))
    state_key = f"{key}_speech"
    stored = st.session_state.get(state_key)
    if stored and stored["digest"] != digest:
        stored = None  # The text changed, so the old audio no longer matches.

    play_now = False
    if stored is None or stored["result"]["status"] != "ok":
        failed_before = stored is not None
        slot = st.empty()  # Holds the button so it can disappear once audio exists.
        clicked = slot.button("Try the audio again" if failed_before else label,
                              key=f"{key}_listen")
        if clicked or (autoplay and not failed_before):
            with st.spinner("Creating audio..."):
                result = synthesize_speech(text, voice=voice)
            stored = {"digest": digest, "result": result}
            st.session_state[state_key] = stored
            if result["status"] == "ok":
                slot.empty()
                play_now = True
    if stored is None:
        return None

    result = stored["result"]
    if result["status"] != "ok":
        st.error(result["error"])
        return result
    # Autoplay only right after the audio is created; later reruns just show the player.
    st.audio(result["audio"], format=result["mime_type"], autoplay=play_now)
    if result["truncated"]:
        st.caption("This answer is long, so only the first part is read aloud.")
    return result

def show_illustration(result: dict | None) -> None:
    """Show the example chart from create_illustration, or a short note when
    there is none (graded work) or it failed. Shows nothing when no chart was needed."""
    import streamlit as st

    if not result:
        return
    if result["status"] != "ok":
        st.caption(f"Example chart unavailable: {result['error']}")
    elif result.get("image"):
        # Capped width so the example supports the answer instead of filling a wide screen.
        st.image(result["image"], caption=result["spec"]["caption"], width=ILLUSTRATION_WIDTH_PX)
    elif result.get("note"):
        st.caption(result["note"])
