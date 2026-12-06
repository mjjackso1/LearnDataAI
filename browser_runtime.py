"""Run Code Workspace cells in the student's browser, not on the server.

Used by code_workspace.py. The server never executes student code, so no cell can
reach the OpenAI key or anything else on the server.

  - Python cells run in Pyodide (Python compiled to WebAssembly) inside a Web Worker.
    The worker runs code_workspace.run_code, Corinthian's Jupyter-style runner,
    unchanged: its source is sent to the browser once.
  - R cells run in webR (R compiled to WebAssembly), which has its own worker.
  - Both keep variables between cells until Restart kernel.

ask() in a Python cell: the browser cannot call the model (the key stays on the
server). When a cell calls ask(), the worker stops the cell and sends the question
here; the app asks the model with its own ask(), then the cell runs again with the
answer filled in. So a cell that calls ask() runs twice; anything it does before
the ask() call happens twice. run_code's AI suggestions for errors work the same way.

Flow: run_cell() queues a job -> mount() passes the current job to the component ->
the browser runs it and sends back a "result" trigger -> _on_result() stores the
outputs on the cell (or answers an ask() and re-sends the job) and starts the next job.
"""
from __future__ import annotations

import base64
import inspect
import io
import json
import uuid
from types import SimpleNamespace

import streamlit as st

PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/"
WEBR_URL = "https://webr.r-wasm.org/v0.6.1/"
MAX_ASKS_PER_CELL = 10

JOB_KEY, QUEUE_KEY, RESTART_KEY = "browser_job", "browser_queue", "browser_restart"
COMPONENT_KEY = "code_runner"

# Python that runs inside Pyodide around run_code. {fresh_namespace} and {run_code}
# are filled with the source of those functions from code_workspace.py.
PY_BOOT = '''
import ast, base64, contextlib, io, json, os, sys, traceback
os.environ["MPLBACKEND"] = "Agg"


class NeedAsk(BaseException):
    """Raised when a cell calls ask(): the app answers it, then the cell runs again."""


_answers = {{}}


def ask(prompt, system="You are a helpful assistant.", max_tokens=1024, history=None):
    """Ask the selected model. The app makes the call, so the key never reaches the browser."""
    key = json.dumps([str(prompt), str(system), int(max_tokens), list(history or [])])
    if key in _answers:
        reply = _answers[key]
        if reply.get("error"):
            raise RuntimeError(reply["error"])
        return reply["text"]
    raise NeedAsk(key)


{fresh_namespace}

{run_code}

_ns = fresh_namespace()


def _encode(kind, data):
    if kind == "image":
        return kind, base64.b64encode(data).decode()
    if kind != "value":
        return kind, data
    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(data, (pd.DataFrame, pd.Series)):
        frame = data.to_frame() if isinstance(data, pd.Series) else data
        return kind, {{"table": frame.head(1000).to_json(orient="split", date_format="iso",
                                                        default_handler=str)}}
    if isinstance(data, str):
        return kind, {{"str": data}}
    return kind, {{"repr": repr(data)}}


def _run_cell(src, answers_json):
    _answers.clear()
    _answers.update(json.loads(answers_json))
    try:
        outputs = run_code(src, _ns)
    except NeedAsk as request:
        plt = sys.modules.get("matplotlib.pyplot")
        if plt is not None:
            plt.close("all")  # the cell runs again, so drop half-drawn figures
        return json.dumps({{"ask": request.args[0]}})
    except BaseException as exc:  # run_code catches Exception; this covers exit() in a cell
        outputs = [("error", f"{{type(exc).__name__}}: {{exc}}")]
    return json.dumps({{"outputs": [_encode(k, d) for k, d in outputs]}})
'''

CSS = """
.lda-status { font-size: 0.85rem; opacity: 0.75; min-height: 1.2em; }
"""

HTML = '<div class="lda-status"></div>'

JS = """
const PYODIDE = "__PYODIDE__";
const WEBR = "__WEBR__";

// Python runs in a module Web Worker so a long or endless cell never freezes the page.
const WORKER_SRC = `
import { loadPyodide } from "${PYODIDE}pyodide.mjs";
let ready = null;
let pyodide = null;
self.onmessage = async (event) => {
  const { id, code, answers, boot } = event.data;
  try {
    if (!ready) {
      ready = (async () => {
        pyodide = await loadPyodide({ indexURL: "${PYODIDE}" });
        pyodide.runPython(boot);
      })();
    }
    await ready;
    await pyodide.loadPackagesFromImports(code);
    const out = pyodide.globals.get("_run_cell")(code, JSON.stringify(answers));
    self.postMessage({ id, result: JSON.parse(out) });
  } catch (err) {
    self.postMessage({ id, result: { outputs: [["error", String((err && err.message) || err)]] } });
  }
};
`;

function pythonWorker(rt) {
  if (!rt.py) {
    const url = URL.createObjectURL(new Blob([WORKER_SRC], { type: "text/javascript" }));
    const worker = new Worker(url, { type: "module" });
    const pending = new Map();
    worker.onmessage = (event) => {
      const resolve = pending.get(event.data.id);
      if (resolve) { pending.delete(event.data.id); resolve(event.data.result); }
    };
    worker.onerror = (event) => {
      for (const resolve of pending.values()) {
        resolve({ outputs: [["error", "Python could not start in this browser: " + (event.message || "unknown error")]] });
      }
      pending.clear();
    };
    rt.py = {
      worker,
      run: (message) => new Promise((resolve) => { pending.set(message.id, resolve); worker.postMessage(message); }),
    };
  }
  return rt.py;
}

function getWebR(rt, init) {
  if (!rt.webr) {
    rt.webr = (async () => {
      const { WebR, ChannelType } = await import(WEBR + "webr.mjs");
      const webR = new WebR({ baseUrl: WEBR, channelType: ChannelType.PostMessage });
      await webR.init();
      await webR.evalRVoid(init);
      return webR;
    })();
  }
  return rt.webr;
}

async function bitmapToBase64(bitmap) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";  // R plots are transparent; a white background keeps labels readable on the dark theme
  ctx.fillRect(0, 0, bitmap.width, bitmap.height);
  ctx.drawImage(bitmap, 0, 0);
  const blob = await canvas.convertToBlob({ type: "image/png" });
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

async function conditionMessage(condition) {
  try {
    const message = await condition.get("message");
    return String((await message.toArray())[0]);
  } catch (err) {
    return String(condition);
  }
}

// Returns R's printed output, warnings/errors, and plots, for code_workspace.run_r to turn into outputs.
async function runR(rt, job, init) {
  const webR = await getWebR(rt, init);
  const shelter = await new webR.Shelter();
  try {
    const capture = await shelter.captureR(job.code, {
      withAutoprint: true, captureStreams: true, captureConditions: true,
      captureGraphics: { width: 900, height: 600 }, throwJsException: false,
    });
    let stdout = "", stderr = "", failed = false;
    for (const item of capture.output) {
      if (item.type === "stdout") stdout += item.data + "\\n";
      else if (item.type === "stderr") stderr += item.data + "\\n";
      else if (item.type === "error") { failed = true; stderr += "Error: " + await conditionMessage(item.data) + "\\n"; }
      else if (item.type === "warning") stderr += "Warning message:\\n" + await conditionMessage(item.data) + "\\n";
      else if (item.type === "message") stderr += await conditionMessage(item.data);
    }
    const images = [];
    for (const image of capture.images) images.push(await bitmapToBase64(image));
    return { stdout, stderr, failed, images };
  } finally {
    shelter.purge();
  }
}

export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  const status = parentElement.querySelector(".lda-status");
  // Kernels live on window so they survive Streamlit reruns and page switches.
  const rt = (window.__learnDataAiRuntime ??= { restart: null, results: new Map(), started: new Set() });

  if (data.restart !== rt.restart) {
    if (rt.restart !== null) {  // Restart kernel: stop both runtimes; they restart on the next run.
      if (rt.py) rt.py.worker.terminate();
      if (rt.webr) rt.webr.then((webR) => webR.close()).catch(() => {});
      rt.py = null;
      rt.webr = null;
    }
    rt.restart = data.restart;
  }
  rt.send = setTriggerValue;
  rt.status = status;

  const job = data.job;
  if (!job) { status.textContent = ""; return; }
  if (rt.results.has(job.id)) { setTriggerValue("result", rt.results.get(job.id)); return; }
  if (rt.started.has(job.id)) return;
  rt.started.add(job.id);

  const restartAtStart = rt.restart;
  if (job.lang === "r") {
    status.textContent = rt.webr ? "Running R in your browser..." : "Starting R in your browser (the first run downloads it, which can take a minute)...";
  } else {
    status.textContent = rt.py ? "Running Python in your browser..." : "Starting Python in your browser (the first run downloads it, which can take a minute)...";
  }
  (async () => {
    let result;
    try {
      result = job.lang === "r"
        ? await runR(rt, job, data.r_init)
        : await pythonWorker(rt).run({ id: job.id, code: job.code, answers: job.answers, boot: data.py_boot });
    } catch (err) {
      const message = String((err && err.message) || err);
      result = job.lang === "r"
        ? { stdout: "", stderr: "Error: " + message + "\\n", failed: true, images: [] }
        : { outputs: [["error", message]] };
    }
    if (rt.restart !== restartAtStart) return;  // Restart kernel was pressed meanwhile.
    const payload = { id: job.id, ...result };
    rt.results.set(job.id, payload);
    rt.status.textContent = "";
    rt.send("result", payload);
  })();
}
""".replace("__PYODIDE__", PYODIDE_URL).replace("__WEBR__", WEBR_URL)

_runner = st.components.v2.component("learndataai_code_runner", html=HTML, css=CSS, js=JS)


def _workspace():
    import code_workspace  # imported here: code_workspace imports this module
    return code_workspace


@st.cache_data(show_spinner=False)
def _py_boot(source_key: str) -> str:
    cw = _workspace()
    return PY_BOOT.format(fresh_namespace=inspect.getsource(cw.fresh_namespace),
                          run_code=inspect.getsource(cw.run_code))


def queue_cell(cell, src):
    """Ask the browser to run a cell. Outputs arrive later through _on_result()."""
    cell["pending"] = True
    cell["outputs"] = []
    st.session_state.setdefault(QUEUE_KEY, []).append(
        {"cell_id": cell["id"], "lang": cell["type"], "code": src})
    _start_next()


def _start_next():
    queue = st.session_state.setdefault(QUEUE_KEY, [])
    if st.session_state.get(JOB_KEY) or not queue:
        return
    job = queue.pop(0)
    job.update(id=uuid.uuid4().hex, answers={}, asks=0)
    st.session_state[JOB_KEY] = job


def restart():
    """Stop both runtimes in the browser (variables are lost) and cancel queued cells."""
    st.session_state[RESTART_KEY] = uuid.uuid4().hex
    st.session_state[QUEUE_KEY] = []
    st.session_state[JOB_KEY] = None
    for cell in st.session_state.get("cells", []):
        cell.pop("pending", None)


def _find_cell(cell_id):
    return next((c for c in st.session_state.get("cells", []) if c["id"] == cell_id), None)


def _decode(kind, data):
    """A Python output from the browser, in the form code_workspace.render_output expects."""
    if kind == "image":
        return kind, base64.b64decode(data)
    if kind != "value":
        return kind, data
    if "table" in data:
        import pandas as pd
        return kind, pd.read_json(io.StringIO(data["table"]), orient="split")
    if "str" in data:
        return kind, data["str"]
    return kind, _ReprText(data["repr"])


class _ReprText:
    """A value from the browser, shown with repr() exactly as it looked there."""

    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return self.text


def _redact(text):
    from review_chatbot import get_openai_api_key
    key = get_openai_api_key() or ""
    return text.replace(key, "[hidden]") if len(key) >= 8 else text


def _answer(job, key):
    """Answer one ask() from a cell with the app's ask(), which holds the key."""
    if job["asks"] >= MAX_ASKS_PER_CELL:
        return {"error": f"A cell can call ask() at most {MAX_ASKS_PER_CELL} times."}
    job["asks"] += 1
    try:
        prompt, system, max_tokens, history = json.loads(key)
        return {"text": _workspace().ask(prompt, system=system, max_tokens=max_tokens,
                                         history=history)}
    except Exception as exc:
        return {"error": _redact(f"{type(exc).__name__}: {exc}")}


def _on_result():
    result = (st.session_state.get(COMPONENT_KEY) or {}).get("result")
    job = st.session_state.get(JOB_KEY)
    if not result or not job or result.get("id") != job["id"]:
        return  # a late result from before Restart kernel, or one already handled
    if "ask" in result:
        job["answers"][result["ask"]] = _answer(job, result["ask"])
        job["id"] = uuid.uuid4().hex  # same cell again, now with the answer
        return
    cell = _find_cell(job["cell_id"])
    if cell is not None:
        cell.pop("pending", None)
        try:
            if job["lang"] == "r":
                images = [base64.b64decode(img) for img in result.get("images", [])]
                proc = SimpleNamespace(stdout=result.get("stdout", ""), stderr=result.get("stderr", ""),
                                       returncode=1 if result.get("failed") else 0, images=images)
                cell["outputs"] = _workspace().run_r(job["code"], proc)
            else:
                cell["outputs"] = [_decode(kind, data) for kind, data in result.get("outputs", [])]
        except Exception as exc:
            cell["outputs"] = [("error", f"Could not read the cell's result: {exc}")]
    st.session_state[JOB_KEY] = None
    _start_next()


def mount():
    """Draw the runner (a status line) and hand the current job to the browser."""
    cw = _workspace()
    st.session_state.setdefault(RESTART_KEY, uuid.uuid4().hex)
    job = st.session_state.get(JOB_KEY)
    data = {
        "job": {k: job[k] for k in ("id", "lang", "code", "answers")} if job else None,
        "restart": st.session_state[RESTART_KEY],
        "py_boot": _py_boot(inspect.getsource(cw.run_code) + inspect.getsource(cw.fresh_namespace)),
        "r_init": cw.R_ASK + "\nwebr::shim_install()\n",
    }
    _runner(data=data, key=COMPONENT_KEY, on_result_change=_on_result)
