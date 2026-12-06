# LearnDataAI

Evidence checking learning assistant for Introduction to Data Science. Streamlit UI by Mera Singh; backend modules by the team members listed below.

Live app: https://learndataai.streamlit.app

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The Review Chatbot, Coaching Chatbot, voice features, and image explanations need an OpenAI API key (see below). The Overview page and code cells in the Code Workspace run without one; the workspace's AI features need it.

Code Workspace cells run in the student's browser, so the server needs neither R nor any extra setup. The browser downloads Python (Pyodide) and R (webR) from public CDNs the first time a cell runs.

## Team and status

| File | Owner | Due | Status |
| --- | --- | --- | --- |
| app.py | Mera Singh | Nov 30 | UI complete; all pages connected |
| code_workspace.py, browser_runtime.py | Corinthian Ewesuedo | Nov 30 | R and Python notebook implemented and connected; cells run in the browser |
| review_chatbot.py | Mack Jackson and Latonya Smith | Dec 1 | Evidence analysis and interpretation evaluation implemented |
| coaching_chatbot.py | Lakeitha Beal | Dec 1 | Implemented and connected |
| media.py | Jamie Sterling | Dec 2 | Implemented and connected |
| course_materials.py | Shared coordination | Dec 2 | Course corpus retrieval (RAG with ChromaDB) and student uploads implemented |

## Secrets

The app needs an OpenAI API key and the key that decrypts the course materials. Locally, create `.streamlit/secrets.toml` (already in `.gitignore`):

```toml
OPENAI_API_KEY = "your-key"
# OPENAI_MODEL = "gpt-5.4-mini"                 # optional: chat/vision model
# OPENAI_TRANSCRIBE_MODEL = "gpt-4o-mini-transcribe"  # optional: speech-to-text
# OPENAI_TTS_MODEL = "gpt-4o-mini-tts"          # optional: text-to-speech
# OPENAI_TTS_VOICE = "coral"                    # optional: read-aloud voice
COURSE_CORPUS_KEY = "..."                       # decrypts course_corpus.jsonl.enc
```

On Streamlit Community Cloud, add the same lines under the app's **Settings → Secrets**. Environment variables with the same names also work. Keep keys in Streamlit secrets or environment variables, never in Git.

The app is public and has no login, so anyone with the link can use its AI features on your OpenAI account. Give the app its own OpenAI project key with a monthly spending limit.

## Review Chatbot

The student uploads a chart or R output (PNG, JPG, JPEG, or PDF), writes an interpretation, and selects **Submit for review**. `review_chatbot.py` handles it in two steps.

**1. Evidence analysis**: `analyze_evidence(file_bytes, filename, mime_type)`

- Sends the file to the OpenAI multimodal API and returns structured evidence: chart type, title, axes (label, units, scale, range), legend, variables, trends, statistical values, outliers, and R code, results, warnings, and errors.
- PDFs: the first 5 pages are converted to images, and any embedded text is passed along so R output is read exactly.
- Records only what is visible. Missing or illegible details are listed as unreadable rather than guessed.
- A local check flags blurry and very low-resolution images. Flagged files are marked low confidence, and on blurry files any text the model read is listed as unverified instead of being treated as evidence.
- The full output format is documented in the EVIDENCE CONTRACT comment in `review_chatbot.py`.

**2. Interpretation evaluation**: `evaluate_interpretation(result, interpretation, rubric, assignment_type)`

- Splits the interpretation into claims and labels each one supported, contradicted, cannot be verified, or not shown in the file.
- Lists misconceptions with corrections and important points the student missed, rates each rubric criterion, and writes feedback addressed to the student.
- Claims that depend on unreadable parts of the file are never marked wrong. Review confidence is never higher than the evidence confidence.
- Uses `DEFAULT_RUBRIC` (main pattern, accurate use of evidence, unusual features, appropriate conclusions). The course's grading criteria score whole assignments on a 0-3 scale, so they are not used as the rubric for a single interpretation.
- **Course materials**: the 4 course excerpts most related to the interpretation and the chart (see Course Materials and RAG) are passed to the review, which uses them only to explain corrections and feedback in the course's terms and cites them, for example (Lecture-08.pdf, page 36). Verdicts still come only from the file. **Course materials used** under the feedback lists the excerpts.
- **Graded work**: the review still says which claims to re-check, but corrections, missed points, and feedback are hints that point to the part of the file to look at again, without stating the answer (matching the Coaching Chatbot).

Students can also record their interpretation with the microphone instead of typing it (it is transcribed into the box for them to check), and select **Listen** to hear the feedback read aloud.

The page shows both results under **Evidence** and **Interpretation review**. Resubmitting the same file with a new interpretation reuses the evidence and only reruns the review.

**Known limitations**

- Very blurry or tiny images can't be read reliably. The app flags them and asks for a clearer upload.
- Model output varies between runs, and the review can occasionally misjudge a claim. Treat its feedback as guidance, not a grade.

## Coaching Chatbot

The student asks a question (typed or recorded), picks a response format and assignment type, and selects **Ask coach**. `coaching_chatbot.py` answers with `coach(question, mode, assignment_type, evidence_result, review_result, rubric, course_context, history)`.

- **Response formats**: Guided hint (leading questions, no answer), Written explanation (3 to 5 numbered steps), or Practice question (a new question, no answer).
- **Graded work** always gets a guided hint, whatever format was requested, and the coach never writes the interpretation for the student.
- **Attachments** (optional): a chart, either the one already analyzed on the Review Chatbot page or a new upload, and a course image explained on the Course Materials page. When the attached chart matches the Review Chatbot upload, its interpretation review is passed to the coach as well.
- **Explain my chart / course image** asks the coach to explain the attachments directly, without a typed question.
- Answers come with a **Listen** button and, when it helps, an example chart drawn with matplotlib. Example charts are off for graded work so they cannot give away an answer.
- The coach answers only from the evidence and material it is given and never states details the evidence lists as unreadable.
- **Follow-ups**: the coach remembers the last 3 questions and answers in the session, so students can ask follow-up questions. **Start over** clears them.

## Media (`media.py`)

Shared audio and image features used by the chatbot pages. Every function returns a result dict with `status` and `error` instead of raising.

| Feature | Functions | Notes |
| --- | --- | --- |
| Speech-to-text | `transcribe_audio`, `voice_input` | Microphone recorder, falls back to an audio file upload. Max 25 MB. |
| Text-to-speech | `synthesize_speech`, `listen_button` | Cleans up Markdown before reading. Long answers are cut at 4,096 characters. |
| Chart input for the coach | `analyze_chart_upload`, `chart_input` | Reuses `analyze_evidence`; results are cached per file. |
| Example charts | `create_illustration`, `show_illustration` | The model picks a chart template and labels; the chart is drawn locally from synthetic data. Labels that match the student's own file are replaced so the example does not reproduce their chart. |
| Course image explanations | `describe_course_image`, `explain_attachment`, `explain_course_files`, `course_image_input` | PNG, JPG, JPEG, and PDF. Images explained on Course Materials become available on the Coaching Chatbot page. |

## Code Workspace

A notebook built into the app (`code_workspace.py`). Students add R, Python, or Markdown cells (R is the default), run them one at a time or with **Run all**, reorder or delete them, and download the notebook as `.ipynb`.

Cells run in the student's own browser, not on the server (`browser_runtime.py`):

- **R cells** run in [webR](https://docs.r-wasm.org/webr/latest/) (R compiled to WebAssembly). One R session per notebook, so variables and loaded packages carry over between cells. Plots, warnings, and errors are shown under the cell. Packages install from the webR repository with `install.packages()`; not every CRAN package is available.
- **Python cells** run in [Pyodide](https://pyodide.org) (Python compiled to WebAssembly) in a background worker, using Corinthian's `run_code` unchanged: printed output, the last expression's value, pandas tables, and matplotlib charts are shown under the cell, and variables carry over between cells. numpy, pandas, matplotlib, scipy, and other Pyodide packages load automatically when imported.
- **The first run** of each language downloads it (about 5 to 10 seconds for R and 10 to 15 for Python on a good connection). After that a cell takes about a second.
- **When a cell fails**, the error is shown with an AI explanation, suggestions, and corrected code.
- **`ask("...")` in Python cells** queries the model. The browser sends the question to the app, the app calls the model, and the cell runs again with the answer, so code before the `ask()` call in that cell runs twice. `ask()` is not available in R cells.
- **Sidebar**: pick the model (14 OpenAI models; the default is the app-wide `OPENAI_MODEL`), generate a cell with the **AI cell assistant**, **Run all**, **Restart kernel** (clears variables in both languages and stops a cell that never finishes), or download the notebook.

**Security**

The server never runs student code, so no cell can reach the OpenAI key, Streamlit secrets, or anything else on the server. The key is never sent to the browser: model calls from `ask()`, error suggestions, and the AI cell assistant are made by the app. Students' code can only affect their own browser tab.

## Course Materials and RAG

The course materials (lectures, homework, labs, worked examples, syllabus, grading criteria, and final project: 655 excerpts from 67 files) are in `course_corpus.jsonl.enc`. They are the instructor's copyrighted materials, so the file is encrypted with Fernet and only the app can read it, using the `COURSE_CORPUS_KEY` secret. Never commit the decrypted corpus or the key.

`course_materials.py` handles retrieval:

- **Indexing**: when the server starts, the app decrypts the file in memory in the background, embeds each excerpt with OpenAI `text-embedding-3-small`, and stores them in an in-memory ChromaDB collection. This takes about 10 seconds, once per server start. Nothing decrypted is written to disk. If it fails (a missing secret, an OpenAI outage), it is retried a minute later.
- **Review Chatbot**: each review retrieves the 4 excerpts most related to the student's interpretation and the chart's summary and uses them to explain corrections (never to judge claims).
- **Coaching Chatbot**: each question retrieves the 4 most related excerpts from the course materials and the student's own uploads (cosine distance 0.65 or less; title-only slides are skipped) and passes them to the coach, which cites them in a "Source:" line. **Course materials used** under the answer lists the excerpts.
- **Course Materials page**: shows whether the corpus is loaded.
- **Student uploads**: on the Course Materials page, students pick **Personal notes** or **Other files** and upload PDF, Word (.docx), PowerPoint (.pptx), or .txt files. They are split into excerpts and indexed in a separate collection for that session only, labeled as the student's own (for example "Your upload (Personal notes): notes.pdf, page 2"). They appear under **Your materials** with a **Remove** button. Other students cannot retrieve them, and they are deleted after 2 hours unused or when the server restarts. PNG, JPG, and PDF uploads also get **Explain this image**.

The app is public, so anyone with the link can see course excerpts through the chatbots' answers.

**Updating the corpus**: build the new `course_corpus.jsonl` (one JSON object per line with `id`, `source`, `topic`, and `text`), encrypt it with the same key, and commit only the encrypted file. Restart the app afterward so it re-indexes.

```python
import tomllib
from cryptography.fernet import Fernet
key = tomllib.load(open(".streamlit/secrets.toml", "rb"))["COURSE_CORPUS_KEY"]
with open("course_corpus.jsonl", "rb") as f:
    encrypted = Fernet(key.encode()).encrypt(f.read())
open("course_corpus.jsonl.enc", "wb").write(encrypted)
# Then delete course_corpus.jsonl; never commit the decrypted file.
```

## Other project files

| File | Purpose |
| --- | --- |
| `requirements.txt` | Python packages, pinned to tested versions with a ceiling at the next major version (minor version for ChromaDB). |
| `.streamlit/config.toml` | The dark theme (colors, borders, corner radius). `app.py` adds only typography and metric-card styling. |
| `.devcontainer/devcontainer.json` | GitHub Codespaces setup. Its dev server turns off CORS and XSRF checks so file uploads work through the Codespace's forwarded port; this does not affect the deployed app. |
| `course_corpus.jsonl.enc` | The encrypted course materials (see above). |

## Schedule

Final integration and presentation: December 6, 2026.
