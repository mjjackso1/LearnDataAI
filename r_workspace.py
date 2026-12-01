# Owner: Corinthian Ewesuedo
# TODO: connect Deepnote Notebooks API and return R execution output to UI. - correction: building it from ground up, Deepnote Notebooks required payment
import ast
import base64
import contextlib
import io
import os
import sys
import traceback
import uuid

os.environ.setdefault("MPLBACKEND", "Agg")  # headless matplotlib

import streamlit as st
import matplotlib.pyplot as plt
PROVIDERS = {
    "OpenAI": {"env": "OPENAI_API_KEY", "model": "gpt-4o"},  # swap for your model
    #"Anthropic": {"env": "ANTHROPIC_API_KEY", "model": "claude-sonnet-5-5"},
}

st.set_page_config(page_title="LLM Notebook", layout="wide")

#Here, we define the API key retrieval function for the OpenAI provider.
def _api_key(provider):
    key = os.getenv(PROVIDERS[provider]["env"]) or st.session_state.get("api_key")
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
        resp = OpenAI(api_key=key).chat.completions.create(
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
        if buf.getvalue():
            outputs.append(("text", buf.getvalue()))
        outputs.append(("error", traceback.format_exc()))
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
if "ns" not in st.session_state:
    st.session_state.ns = fresh_namespace()
    st.session_state.cells = []
    st.session_state.counter = 0

#In this function we have three parameters: kind, which is for the code, the source, which is the initial content, and index, which is the insertion position
#First we create the cell metadata using uuid, which is a universally unique identifier, or a bit number to uniquely identify information across systems.
#Then we generate a random ID using uuid with each cell getting a unique identifier. Then we store cell codes separately which leads to storing the actual code text.
def add_cell(kind="code", source="", index=None):
    cell = {"id": uuid.uuid4().hex[:8], "type": kind, "outputs": [], "n": None}
    st.session_state[f"src_{cell['id']}"] = source
    cells = st.session_state.cells #adds cells to notebook
    cells.insert(len(cells) if index is None else index, cell)

#getting source code for a specific cell, retrieving the uuid and then the text within the cell.
def get_src(cell):
    return st.session_state.get(f"src_{cell['id']}", "")

#Next, we execute one notebook cell, skipping non-code cells. In other words, this gets code from the cell
#executes it, uses the shared namespace and stores outputs.
def run_cell(cell):
    if cell["type"] != "code":
        return
    st.session_state.counter += 1
    cell["n"] = st.session_state.counter #stores execution number
    cell["outputs"] = run_code(get_src(cell), st.session_state.ns)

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
    st.session_state.ns = fresh_namespace() #erases all variables
    st.session_state.counter = 0 #resetting execution numbering
    for c in st.session_state.cells: #looping through all the cells, and removes outputs and execution numbers
        c["outputs"], c["n"] = [], None

#Below, builds a text summary of the notebook for the LLM to understand the current state, and give the LLM context
def notebook_context(max_chars=6000):
    """Serialize the notebook so the LLM can see what exists so far."""
    parts = [] #storage list
    for c in st.session_state.cells: #processing each cell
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
    system = (
        "You write Python code for one cell of a Jupyter-style notebook. "
        "Variables from earlier cells are already in scope. "
        "A helper `ask(prompt)` calls an LLM and returns a string. "
        "Return ONLY code, no markdown fences, no explanation."
    )
    prompt = f"Notebook so far:\n{notebook_context()}\n\nWrite a new cell that does: {request}"
    try: #here we call the LLM, AI model
        code = ask(prompt, system=system, max_tokens=1500).strip()
        if code.startswith("```"):
            code = code.split("\n", 1)[1].rsplit("```", 1)[0]
        add_cell("code", code)
        st.session_state.gen_error = None
    except Exception as e:
        st.session_state.gen_error = str(e)

#And here we convert the notebook into a real Jupyter notebook file or format
#Loading Jupyter noteboook library, importing notebook constructors used to build notebook structure
def to_ipynb():
    import nbformat
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

    nb = new_notebook(cells=[ #creating empty notebook object/creating list of notebook cells
        (new_code_cell if c["type"] == "code" else new_markdown_cell)(get_src(c))
        for c in st.session_state.cells #looping through all streamlit cells, choosing constructor and filling cell with source text
    ])
    return nbformat.writes(nb) #returning output from LLM to notebook block


#Sidebar formatting
with st.sidebar:
    st.header("Notebook")
    provider = st.selectbox("Provider", list(PROVIDERS), key="provider")
    st.text_input("Model", value=PROVIDERS[provider]["model"], key="model")
    if not os.getenv(PROVIDERS[provider]["env"]):
        st.text_input(f"{provider} API key", type="password", key="api_key")

    st.subheader("AI cell assistant")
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


st.title("LLM Notebook")

if not st.session_state.cells: #creating the first cell here, if notebook is empty
    add_cell(
        "code",
        'reply = ask("Write a haiku about notebooks.")\nprint(reply)',
    )

for i, cell in enumerate(st.session_state.cells): #looping through every notebook cell
    cid = cell["id"]
    with st.container(border=True): #creating a container or border box for each cell
        label = f"In [{cell['n']}]" if cell["n"] else "In [ ]" #Jupyter stype labels In[]
        left, mid = st.columns([1, 11]) #two column layout
        left.caption(label if cell["type"] == "code" else "Markdown")

        st.text_area(
            "cell", key=f"src_{cid}", label_visibility="collapsed",
            height=max(100, 24 * (get_src(cell).count("\n") + 2)),
        )
        #control buttons for the cells ie. run, delete
        b = st.columns([1, 1, 1, 1, 1, 6])
        b[0].button("Run", key=f"run_{cid}", on_click=run_cell, args=(cell,))
        b[1].button("↑", key=f"up_{cid}", on_click=move_cell, args=(i, -1))
        b[2].button("↓", key=f"dn_{cid}", on_click=move_cell, args=(i, 1))
        b[3].button("Del", key=f"del_{cid}", on_click=delete_cell, args=(i,))
        b[4].button(
            "M↔C", key=f"ty_{cid}",
            on_click=lambda c=cell: c.update(type="markdown" if c["type"] == "code" else "code"),
        )

        if cell["type"] == "markdown":
            st.markdown(get_src(cell))
        for kind, data in cell["outputs"]:
            render_output(kind, data)
#creating buttons at the bottom for creating a blank code cell or adding a markdown cell
c1, c2, _ = st.columns([1, 1, 6])
c1.button("+ Code", on_click=add_cell, args=("code",))
c2.button("+ Markdown", on_click=add_cell, args=("markdown",))
