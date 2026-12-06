# LearnDataAI

Evidence checking learning assistant for Introduction to Data Science. Streamlit UI by Mera Singh; backend modules by the team members listed below.

Live app: https://learndataai.streamlit.app

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The Review Agent, Coaching Agent, voice features, and image explanations need an OpenAI API key (see below). The Overview page and code cells in the Code Workspace run without one; the workspace's AI features need it.

R cells need R installed (`Rscript` on your PATH). Streamlit Community Cloud installs it from `packages.txt`; locally, install R from https://cran.r-project.org or run `sudo apt-get install r-base-core`.

## Team and status

| File | Owner | Due | Status |
| --- | --- | --- | --- |
| app.py | Mera Singh | Nov 30 | UI complete; all pages connected except course material storage |
| code_workspace.py, sandbox.py | Corinthian Ewesuedo | Nov 30 | R and Python notebook implemented, sandboxed, and connected |
| review_agent.py | Mack Jackson and Latonya Smith | Dec 1 | Evidence analysis and interpretation evaluation implemented |
| coaching_agent.py | Lakeitha Beal | Dec 1 | Implemented and connected |
| media.py | Jamie Sterling | Dec 2 | Implemented and connected |
| course_materials.py | Shared coordination | Dec 2 | Placeholder |
| tests/README.md | All members | Dec 4 | Not started |

## OpenAI API key

Locally, create `.streamlit/secrets.toml` (already in `.gitignore`):

```toml
OPENAI_API_KEY = "your-key"
# OPENAI_MODEL = "gpt-5.4-mini"                 # optional: chat/vision model
# OPENAI_TRANSCRIBE_MODEL = "gpt-4o-mini-transcribe"  # optional: speech-to-text
# OPENAI_TTS_MODEL = "gpt-4o-mini-tts"          # optional: text-to-speech
# OPENAI_TTS_VOICE = "coral"                    # optional: read-aloud voice
```

On Streamlit Community Cloud, add the same lines under the app's **Settings → Secrets**. An `OPENAI_API_KEY` environment variable also works. Keep API keys in Streamlit secrets or environment variables, never in Git.

## Review Agent

The student uploads a chart or R output (PNG, JPG, JPEG, or PDF), writes an interpretation, and selects **Submit for review**. `review_agent.py` handles it in two steps.

**1. Evidence analysis**: `analyze_evidence(file_bytes, filename, mime_type)`

- Sends the file to the OpenAI multimodal API and returns structured evidence: chart type, title, axes (label, units, scale, range), legend, variables, trends, statistical values, outliers, and R code, results, warnings, and errors.
- PDFs: the first 5 pages are converted to images, and any embedded text is passed along so R output is read exactly.
- Records only what is visible. Missing or illegible details are listed as unreadable rather than guessed.
- A local check flags blurry and very low-resolution images. Flagged files are marked low confidence, and on blurry files any text the model read is listed as unverified instead of being treated as evidence.
- The full output format is documented in the EVIDENCE CONTRACT comment in `review_agent.py`.

**2. Interpretation evaluation**: `evaluate_interpretation(result, interpretation, rubric, assignment_type)`

- Splits the interpretation into claims and labels each one supported, contradicted, cannot be verified, or not shown in the file.
- Lists misconceptions with corrections and important points the student missed, rates each rubric criterion, and writes feedback addressed to the student.
- Claims that depend on unreadable parts of the file are never marked wrong. Review confidence is never higher than the evidence confidence.
- Uses `DEFAULT_RUBRIC` until instructor rubrics come from Course Materials.

Students can also record their interpretation with the microphone instead of typing it (it is transcribed into the box for them to check), and select **Listen** to hear the feedback read aloud.

The page shows both results under **Evidence** and **Interpretation review**. Resubmitting the same file with a new interpretation reuses the evidence and only reruns the review.

**Known limitations**

- Very blurry or tiny images can't be read reliably. The app flags them and asks for a clearer upload.
- Model output varies between runs, and the review can occasionally misjudge a claim. Treat its feedback as guidance, not a grade.

## Coaching Agent

The student asks a question (typed or recorded), picks a response format and assignment type, and selects **Ask coach**. `coaching_agent.py` answers with `coach(question, mode, assignment_type, evidence_result, review_result, rubric, course_context)`.

- **Response formats**: Guided hint (leading questions, no answer), Written explanation (3 to 5 numbered steps), or Practice question (a new question, no answer).
- **Graded work** always gets a guided hint, whatever format was requested, and the coach never writes the interpretation for the student.
- **Attachments** (optional): a chart, either the one already analyzed on the Review Agent page or a new upload, and a course image explained on the Course Materials page. When the attached chart matches the Review Agent upload, its interpretation review is passed to the coach as well.
- **Explain my chart / course image** asks the coach to explain the attachments directly, without a typed question.
- Answers come with a **Listen** button and, when it helps, an example chart drawn with matplotlib. Example charts are off for graded work so they cannot give away an answer.
- The coach answers only from the evidence and material it is given and never states details the evidence lists as unreadable.

## Media (`media.py`)

Shared audio and image features used by the agent pages. Every function returns a result dict with `status` and `error` instead of raising.

| Feature | Functions | Notes |
| --- | --- | --- |
| Speech-to-text | `transcribe_audio`, `voice_input` | Microphone recorder (Streamlit 1.40+), falls back to an audio file upload. Max 25 MB. |
| Text-to-speech | `synthesize_speech`, `listen_button` | Cleans up Markdown before reading. Long answers are cut at 4,096 characters. |
| Chart input for the coach | `analyze_chart_upload`, `chart_input` | Reuses `analyze_evidence`; results are cached per file. |
| Example charts | `create_illustration`, `show_illustration` | The model picks a chart template and labels; the chart is drawn locally from synthetic data. Labels that match the student's own file are replaced so the example does not reproduce their chart. |
| Course image explanations | `describe_course_image`, `explain_attachment`, `explain_course_files`, `course_image_input` | PNG, JPG, JPEG, and PDF. Images explained on Course Materials become available on the Coaching Agent page. |

## Code Workspace

A notebook built into the app (`code_workspace.py`). Students add R, Python, or Markdown cells (R is the default), run them one at a time or with **Run all**, reorder or delete them, and download the notebook as `.ipynb`.

- **R cells** run with `Rscript`. Variables are saved between R cells (packages are not yet, so repeat `library()` in each cell that needs it), and base R plots are shown under the cell.
- **Python cells** run in a separate worker process that keeps variables between cells, like Jupyter: printed output, the last expression's value, pandas tables, and matplotlib charts are shown under the cell. Python cells can call `ask("...")` to query the model.
- **When a cell fails**, the error is shown with an AI explanation, suggestions, and corrected code.
- **Sidebar**: pick the model (14 OpenAI models; the default is the app-wide `OPENAI_MODEL`), generate a cell with the **AI cell assistant**, **Run all**, **Restart kernel** (clears variables in both languages), or download the notebook.
- Each cell can run for up to 120 seconds.

**Security: student code cannot read the API key**

No cell runs inside the app process. `sandbox.py` starts every R cell and the Python worker in a child process that locks itself down with Linux Landlock before any student code runs:

- It can read only system and library folders (`/usr`, `/etc`, and Python's and R's library paths) and read and write only its own session's scratch folder.
- It cannot read the app folder, the Streamlit secrets file, other students' scratch folders, or `/proc`, so it cannot see the app's environment or memory.
- Its environment contains only a few variables (`PATH`, locale settings, and its own folders). The OpenAI key, other Streamlit secrets, and host tokens such as `GITHUB_TOKEN` are not passed in.
- `ask()` in Python sends the question to the app, which makes the API call, so the key never enters the worker. `ask()` is not available in R cells.

This was tested from both languages with environment variables, `st.secrets`, reading the secrets file directly and through shell commands, `/proc/<parent>/environ` and `/proc/<parent>/mem`, and listing other folders. All were blocked.

Landlock needs Linux 5.13 or later. On a server without it, the page shows an error and code cells refuse to run rather than run without protection. Cells can still use the network and the server's CPU and memory, so a separate OpenAI project key with a spending limit is still a good idea.

## Course Materials

Students choose **Instructor materials** or **Personal notes** and upload files. Each PNG, JPG, JPEG, or PDF gets an **Explain this image** button that reads the image and shows the coach's explanation with a **Listen** button. Uploads are kept for the current session only; ChromaDB storage (`course_materials.py`) is not connected yet.

## Schedule

Final integration and presentation: December 6.
