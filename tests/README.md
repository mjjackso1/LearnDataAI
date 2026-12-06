# Tests

Fast unit tests for the parts of LearnDataAI that run without calling OpenAI. They need no API key, no course corpus key, and no network.

```bash
pip install -r requirements.txt pytest
python -m pytest tests
```

| File | What it checks |
| --- | --- |
| `test_agents.py` | Graded work always gets a guided hint; the coach sends recent history before the new question; course excerpts are cited by source; the Review Agent adds its graded-work rules only for graded work. |
| `test_course_materials.py` | Upload text is split into excerpts near the size limit; PDF, Word, PowerPoint, and text uploads are read; a missing or wrong `COURSE_CORPUS_KEY` is reported; a failed index is retried after a minute instead of staying broken. |
| `test_workspace.py` | Corinthian's `run_code` shows prints, values, and errors and keeps variables; R results from webR become outputs with AI suggestions on errors; the Python sent to the browser compiles; browser outputs are decoded for `render_output`. |

Not covered here (they need a browser, an API key, or the corpus key): the model's answers, course retrieval quality, and the in-browser R and Python runtimes. Check those by hand in the app.
