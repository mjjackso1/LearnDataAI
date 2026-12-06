#Now includes both Python and R as well as suggestions for the user for both languages
#Code Workspace page. Cells run in the student's browser (browser_runtime.py), never on the server,
#so student code cannot read the API key.
import ast
import base64
import contextlib
import glob
import io
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import uuid
import streamlit as st

from openai import OpenAI

import browser_runtime
from review_agent import get_model_name, get_openai_api_key

@st.cache_resource
def get_openai_client(api_key):
    return OpenAI(api_key=api_key)

os.environ.setdefault("MPLBACKEND", "Agg")  # headless matplotlib


#Models in the sidebar; each was tested with the chat completions call ask() makes.
MODELS = ["gpt-5.5", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.2", "gpt-5.1", "gpt-5",
          "gpt-5-mini", "gpt-5-nano", "gpt-4.1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini", "o3"]

PROVIDERS = {
    "OpenAI": {"env": "OPENAI_API_KEY", "model": "gpt-4o", "models": MODELS}
    
}

#giving the cells different languages, both R and Python
LANGS = {"python": "Python", "r": "R", "markdown": "Markdown"}

# Page config, title, and navigation are owned by app.py, which calls render_workspace().

#Here, we define the API key retrieval function for the OpenAI provider.
def _api_key(provider):
    key = get_openai_api_key() or st.session_state.get("api_key")
    if not key:
        raise RuntimeError(
            f"No API key. Set {PROVIDERS[provider]['env']} or enter it in the sidebar."
        )
    return key


def ask(prompt, system="You are a helpful assistant.", max_tokens=1024, history=None):
    """Call the selected LLM. Usable inside any cell: `ask("Summarize df.describe()")`."""
    provider = st.session_state.get("provider", "OpenAI")
    model = st.session_state.get("model") or PROVIDERS[provider]["model"]
    key = _api_key(provider)
    history = list(history or [])

    if provider == "OpenAI":
        from openai import OpenAI

        messages = [{"role": "system", "content": system}] + history
        messages.append({"role": "user", "content": prompt})
        client = get_openai_client(key)
        resp = client.chat.completions.create(
            model=model, messages=messages, max_completion_tokens=max_tokens
        )
        return resp.choices[0].message.content or ""



#We are finally building a mini Jupypter Notebook kernel inside the application.
#First, we define a function that creates a fresh execution environment, or namespace. 
#This function returns a dictionary that will be used as the global namespace when executing the user code, meaning
#that this code being executed will have access to the variables and functions defined in this namespace.
def fresh_namespace():
    return {"__name__": "__main__", "ask": ask}

#Next, we define a function that executes the user code within the given namespace, capturing output, the last expression, and any matplotlib figures.
def run_code(src, ns):
    """Execute src in ns like Jupyter: capture stdout, last expression, figures."""
    outputs = [] #This creates a list that eventually contains all results of the code execution, including text, values, and images.
    buf = io.StringIO() #creates an in-memory buffer to capture standard output and error messages
    try:
        tree = ast.parse(src)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
            ast.fix_missing_locations(last)
        value = None
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(tree, "<cell>", "exec"), ns)
            if last is not None:
                value = eval(compile(last, "<cell>", "eval"), ns)
        if buf.getvalue():
            outputs.append(("text", buf.getvalue()))
        if value is not None:
            outputs.append(("value", value))
        if "matplotlib.pyplot" in sys.modules:
            plt = sys.modules["matplotlib.pyplot"]
            for num in plt.get_fignums():
                img = io.BytesIO()
                plt.figure(num).savefig(img, format="png", bbox_inches="tight")
                outputs.append(("image", img.getvalue()))
            plt.close("all")
    except Exception:
        err = traceback.format_exc()
        if buf.getvalue():
            outputs.append(("text", buf.getvalue()))
        outputs.append(("error", err))
        try:
            suggestions = ask(
                prompt=f"""
The following Python code produced an error.

Code:
{src}

Error:
{err}

Provide:
1. A short explanation of the error.
2. At least 5 concrete suggestions.
3. A corrected code example if possible.
""",
                system="You are a Python debugging assistant.",
                max_tokens=1000
            )
            outputs.append(("text", suggestions))
        except Exception:
            pass

    return outputs
    

#R cells run in webR, R compiled for the browser (see browser_runtime.py). It keeps one R session
#per notebook, so variables and loaded packages carry over between cells until Restart kernel.
#The browser sends back what R printed (stdout and stderr), whether the cell failed, and any plots;
#run_r below turns that into outputs and adds AI suggestions when the cell failed.

#R cells cannot call the model: the key stays on the server, so ask() in R is a stub that
#explains this (it is defined in each new R session).
#Python generates the AI debugging suggestions for failed R cells, so those still work.
R_ASK = '''
ask <- function(...) {
  stop("ask() is not available in R cells. Use ask() in a Python cell instead.", call. = FALSE)
}
'''

BASE_PKGS = 'c("stats", "graphics", "grDevices", "utils", "datasets", "methods", "base")'


def run_r(src, proc):
    """Turn one R cell's result from webR into outputs. proc has stdout, stderr, returncode, images."""
    outputs = []

    if proc.stdout.strip():
        outputs.append(("text", proc.stdout))
    if proc.stderr.strip():
        if proc.returncode != 0:
            outputs.append(("error", proc.stderr))
            # A non-zero exit code means the R code failed; otherwise stderr is just messages/warnings.
            try:
                suggestions = ask(
                    prompt=f"""
The following R code failed.

Code:
{src}

Error:
{proc.stderr}

Provide:
1. A short explanation.
2. At least 5 suggestions.
3. Corrected R code if possible.
""",
                    system="You are an expert R debugging assistant.",
                    max_tokens=1000
                )
                outputs.append(("text", suggestions))
            except Exception:
                pass
        else:
            outputs.append(("text", proc.stderr))  # warnings and messages from a successful run
    for png in proc.images:  #plots captured by webR, as PNG bytes
        outputs.append(("image", png))
    return outputs


#The exeception above converts the source code into an Abstract Syntax Tree, initializing a variable to store the last expression,
#and then checking whether the last statement was an expression. Then it removes the final expression from the AST and saves it separately.
#However, once the last expression is extracted, we want to evaluate it returning the final answer, which is what mimics the Jupyter behavior where the last expression is displayed automatically.
#Then we check whether anything was printed and store it, and if the last expression produced something, we also store the answer. 
#Futhermore, we check whether matplotlib was imported, getting the module, looping through all open figures, create an in-memory binary buffer with io.BytesIO, and save the plot as a PNG image accordingly.
#We can then add image bytes to outputs and close figures to prevent memory leaks
#Additionally, if anything crashes during execution or we have an undefined variable, the block still runsand if anyting is printed before the crash, we preserve the printed output, store the full stack trace, and still return outputs.


#Here, we are managing the notebook-like interface in Streamlit. This was much easier than purchasing the DeepNote Notebook API. Much cheaper option
#and less expensive.

#We can initialize the notebook state, checking whether this is the first time the user has opened the app.
#Then we create a fresh execution namespace. This becomes the notebook kernel where all variables created by user code lie.
#We then create an empty list to store notebook cells and store the execution count: In [1] for example
def init_state():
    if "ns" not in st.session_state:
        st.session_state.ns = fresh_namespace()
        st.session_state.cells = []
        st.session_state.counter = 0
        st.session_state.r_dir = None #scratch folder for the R kernel

def get_r_dir():
    if st.session_state.r_dir is None:
        st.session_state.r_dir = tempfile.mkdtemp(
            prefix="llm_notebook_r"
        )
    return st.session_state.r_dir


#In this function we have three parameters: kind, which is for the code, the source, which is the initial content, and index, which is the insertion position
#First we create the cell metadata using uuid, which is a universally unique identifier, or a bit number to uniquely identify information across systems.
#Then we generate a random ID using uuid with each cell getting a unique identifier. Then we store cell codes separately which leads to storing the actual code text.
def add_cell(kind="r", source="", index=None):
    cell = {"id": uuid.uuid4().hex[:8], "type": kind, "outputs": [], "n": None}
    st.session_state[f"src_{cell['id']}"] = source
    cells = st.session_state.cells #adds cells to notebook
    cells.insert(len(cells) if index is None else index, cell)

#getting source code for a specific cell, retrieving the uuid and then the text within the cell.
def get_src(cell):
    return st.session_state.get(f"src_{cell['id']}", "")

#Next, we execute one notebook cell, skipping markdown cells. In other words, this gets code from the cell,
#sends it to the Python or R runner, and stores the outputs.
def run_cell(cell):
    if cell["type"] == "markdown":
        return
    st.session_state.counter += 1
    cell["n"] = st.session_state.counter #stores execution number
    browser_runtime.queue_cell(cell, get_src(cell))  #runs in the browser: run_code for Python, webR for R


#executing code in all cells, or running the entire notebook, looping through the cells and executing each
def run_all():
    for c in st.session_state.cells:
        run_cell(c)

#delete a cell at a specific index
def delete_cell(i):
    st.session_state.cells.pop(i)

#moving a cell up or down
def move_cell(i, delta):
    cells = st.session_state.cells
    j = i + delta #computing target position
    if 0 <= j < len(cells): #ensuring the destination exists
        cells[i], cells[j] = cells[j], cells[i] #swap the cell positions

#restarting a kernel, clearing all variables and outputs
def reset_kernel():
    browser_runtime.restart() #erases all Python and R variables (they live in the browser)
    st.session_state.counter = 0 #resetting execution numbering
    for c in st.session_state.cells: #looping through all the cells, and removes outputs and execution numbers
        c["outputs"], c["n"] = [], None

#Below, builds a text summary of the notebook for the LLM to understand the current state, and give the LLM context
def notebook_context(max_chars=6000):
    """Serialize the notebook so the LLM can see what exists so far."""
    parts = [] #storage list
    for c in st.session_state.cells[-10:]: #processing each cell
        parts.append(f"[{c['type']}]\n{get_src(c)}") #adding cell source
        for kind, data in c["outputs"]: #looping through the outputs of the current cell
            if kind in ("text", "error"): #handling printed outputs, tracebacks, text and error outputs
                parts.append(f"[output]\n{data[:800]}") #stores the first 800 characters 
            elif kind == "value": #handle expression result and store representation of the value
                parts.append(f"[output]\n{repr(data)[:800]}")
    return "\n\n".join(parts)[-max_chars:] #Finally, we join all notebook content into one string

#This is the part that finally adds the AI genearted cell feature and the export to Jupyter feature

#so, first we define a function that asks the LLM to create a new notebook cell automatically
def generate_cell():

    request = st.session_state.get("gen_request", "").strip()

    if not request:
        return

    lang = st.session_state.get("gen_lang", "r")

    system = f"""
You are generating code for a notebook cell.

The language has already been chosen by the user.

REQUIRED LANGUAGE: {LANGS[lang]}

Rules:
1. Generate ONLY {LANGS[lang]} code.
2. Never generate Python when the language is R.
3. Never generate R when the language is Python.
4. Return code only.
5. No markdown fences.
6. No explanations.

Additional rules for R:
- Prefer base R whenever possible.
- Avoid external packages unless necessary.
- If using a package, check whether it is installed first.
- When an external package is required, use:

if (!requireNamespace("package_name", quietly = TRUE)) {{
    install.packages("package_name")
}}

before calling library(package_name).

"""

    prompt = f"""
Language: {LANGS[lang]}

Notebook context:

{notebook_context()}

Task:

{request}

Generate a single {LANGS[lang]} notebook cell.
Output only code.
"""

    try:

        code = ask(
            prompt,
            system=system,
            max_tokens=1500
        ).strip()

        if lang == "r":
            bad_tokens = [
                "import ",
                "def ",
                "print(",
                "plt.",
                "pd.",
                "np."
            ]

            if any(tok in code for tok in bad_tokens):
                raise ValueError(
                    "Expected R code but model returned Python."
                )

        elif lang == "python":

            if "<-" in code:
                raise ValueError(
                    "Expected Python code but model returned R."
                )

        add_cell(lang, code)

        st.session_state.gen_error = None

    except Exception as e:
        st.session_state.gen_error = str(e)
#And here we convert the notebook into a real Jupyter notebook file or format
#Loading Jupyter noteboook library, importing notebook constructors used to build notebook structure
def to_ipynb():
    import nbformat
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
    cells = []
    if any(c["type"] == "r" for c in st.session_state.cells):
        cells.append(new_code_cell("%load_ext rpy2.ipython"))
    for c in st.session_state.cells: #looping through all streamlit cells, choosing constructor and filling cell with source text
        if c["type"] == "markdown":
            cells.append(new_markdown_cell(get_src(c)))
        elif c["type"] == "r":
            cells.append(new_code_cell("%%R\n" + get_src(c)))
        else:
            cells.append(new_code_cell(get_src(c)))
    return nbformat.writes(new_notebook(cells=cells)) #returning output from LLM to notebook block


#This portion is the UI layer, drawing the notebook in Streamlit to display outputs
def render_output(kind, data): #receives an output generated by run_code and decides how to display each line of code
    if kind == "text": #handles printed output
        st.code(data, language=None)
    elif kind == "error":
        st.code(data, language="pytb")#displays output in a code block
    elif kind == "image": #handles image output and displays it within the block
        st.image(data)
    elif kind == "value": #returns values.
        try:
            import pandas as pd#dataframe detection here; checking output is dataframe or series and displays interactive table
            if isinstance(data, (pd.DataFrame, pd.Series)):
                st.dataframe(data)
                return
        except ImportError: #what if pandas is not here? pass
            pass
        if isinstance(data, str): #handles strings or text returned by the LLM
            st.markdown(data)  #LLM replies render as markdown
        else:
            st.code(repr(data), language="python")


def render_workspace():
    """Draw the notebook. Called from app.py on the Code Workspace page."""
    init_state()
    #Sidebar formatting (drawn under app.py's navigation)
    with st.sidebar:
        st.header("Notebook")
        provider = st.selectbox("Provider", list(PROVIDERS), key="provider")
        models = PROVIDERS[provider]["models"]
        default = get_model_name() if get_model_name() in models else models[0]  #the app-wide model
        st.selectbox("Model", models, index=models.index(default), key="model")
        if not get_openai_api_key():
            st.text_input(f"{provider} API key", type="password", key="api_key")

        st.subheader("AI cell assistant")
        st.selectbox("Language of the new cell", ["r", "python"], key="gen_lang",
                     format_func=lambda k: LANGS[k])
        st.text_area("Describe the cell you want", key="gen_request", height=100)
        st.button("Generate cell", on_click=generate_cell, use_container_width=True)
        if st.session_state.get("gen_error"):
            st.error(st.session_state.gen_error)

        st.divider()
        st.button("Run all", on_click=run_all, use_container_width=True)
        st.button("Restart kernel", on_click=reset_kernel, use_container_width=True)
        try:
            st.download_button(
                "Download .ipynb", to_ipynb(), "notebook.ipynb", use_container_width=True
            )
        except ImportError:
            st.caption("pip install nbformat to enable .ipynb export")

    if not st.session_state.cells: #creating the first cell here, if notebook is empty
        add_cell(
            "r", ""
        )


    for i, cell in enumerate(st.session_state.cells): #looping through every notebook cell
        cid = cell["id"]
        with st.container(border=True): #creating a container or border box for each cell
            label = f"In [{cell['n']}]" if cell["n"] else "In [ ]" #Jupyter stype labels In[]
            left, mid = st.columns([2, 10]) #two column layout
            left.caption(f"{label} · {LANGS[cell['type']]}" if cell["type"] != "markdown" else "Markdown")

            st.text_area(
                "cell", key=f"src_{cid}", label_visibility="collapsed",
                height=max(100, 24 * (get_src(cell).count("\n") + 2)),
            )
            #control buttons for the cells ie. run, delete, and the language picker for this cell
            b = st.columns([1, 1, 1, 1, 2, 4])
            b[0].button("Run", key=f"run_{cid}", on_click=run_cell, args=(cell,))
            b[1].button("↑", key=f"up_{cid}", on_click=move_cell, args=(i, -1))
            b[2].button("↓", key=f"dn_{cid}", on_click=move_cell, args=(i, 1))
            b[3].button("Del", key=f"del_{cid}", on_click=delete_cell, args=(i,))
            cell["type"] = b[4].selectbox(  #switching a cell between Python, R and Markdown
                "Language", list(LANGS), index=list(LANGS).index(cell["type"]),
                format_func=lambda k: LANGS[k], key=f"lang_{cid}", label_visibility="collapsed",
            )

            if cell["type"] == "markdown":
                st.markdown(get_src(cell))
            if cell.get("pending"):
                st.caption("Running in your browser...")
            for kind, data in cell["outputs"]:
                render_output(kind, data)
    #creating buttons at the bottom for creating a blank R cell, Python cell, or a markdown cell
    c1, c2, c3, _ = st.columns([1, 1, 1.4, 5])
    c1.button("+ R", on_click=add_cell, args=("r",))
    c2.button("+ Python", on_click=add_cell, args=("python",))
    c3.button("+ Markdown", on_click=add_cell, args=("markdown",))
    browser_runtime.mount()  #status line; hands queued cells to the browser
