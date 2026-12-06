"""Run Code Workspace cells where they cannot read the app's files, secrets, or memory.

Used by code_workspace.py. Student Python and R never run inside the app process.
Each one runs in a child process that first locks itself down with Linux Landlock
(kernel 5.13+, no admin rights needed):

  - It can read only system and library folders (/usr, /etc, Python's and R's
    library paths) and read and write only its own scratch folder.
  - Everything else is unreadable: the app folder, the Streamlit secrets file,
    other students' scratch folders, and /proc (so it cannot read the app
    process's environment or memory). Landlock also stops it from ptracing the app.
  - The parent starts it with the API key and other secret names removed from
    its environment.

If the kernel does not support Landlock, the child refuses to run code (fails closed).

Run as:  python -I sandbox.py '<json config>'
  {"mode": "exec", "read": [...], "write": [...], "argv": ["Rscript", "cell.R"]}
  {"mode": "python", "read": [...], "write": [...], "sys_path": [...], "app_dir": "..."}

The Python worker runs code_workspace.run_code (Corinthian's Jupyter-style runner)
unchanged. It loads that module before locking down, then replaces its ask() with one
that forwards the request to the app, so the key never enters the worker.
The second half of this file is the app side: building the locked-down environment,
starting the worker, and passing results back in code_workspace's format.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys

# Landlock syscall numbers are the same on x86_64 and arm64.
_SYS_CREATE_RULESET, _SYS_ADD_RULE, _SYS_RESTRICT_SELF = 444, 445, 446
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38

EXECUTE, WRITE_FILE, READ_FILE, READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
REFER, TRUNCATE, IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15
_READ_ONLY = EXECUTE | READ_FILE | READ_DIR
_FILE_RIGHTS = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV  # rights valid on a file

# Exit code the "exec" mode uses when it cannot lock down, so the app can say why.
SANDBOX_UNAVAILABLE_EXIT = 97


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def landlock_abi() -> int:
    """The kernel's Landlock version, or 0 when it is not available."""
    try:
        abi = _libc().syscall(ctypes.c_long(_SYS_CREATE_RULESET), None, ctypes.c_size_t(0),
                              ctypes.c_uint32(_CREATE_RULESET_VERSION))
    except Exception:
        return 0
    return max(int(abi), 0)


def _handled_access(abi: int) -> int:
    rights = (1 << 13) - 1  # ABI 1: the first 13 filesystem rights
    if abi >= 2:
        rights |= REFER
    if abi >= 3:
        rights |= TRUNCATE
    if abi >= 5:
        rights |= IOCTL_DEV
    return rights


def restrict(read_paths, write_paths) -> None:
    """Lock this process (and anything it starts) to the given paths. Raises OSError."""
    abi = landlock_abi()
    if abi < 1:
        raise OSError("Landlock is not available on this server.")
    libc, handled = _libc(), _handled_access(abi)

    def check(result, what):
        if result < 0:
            raise OSError(ctypes.get_errno(), f"{what} failed: {os.strerror(ctypes.get_errno())}")
        return result

    attr = ctypes.c_uint64(handled)
    ruleset = check(libc.syscall(ctypes.c_long(_SYS_CREATE_RULESET), ctypes.byref(attr),
                                 ctypes.c_size_t(ctypes.sizeof(attr)), ctypes.c_uint32(0)),
                    "landlock_create_ruleset")
    rules = [(p, _READ_ONLY) for p in read_paths] + [(p, handled) for p in write_paths]
    for path, access in rules:
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            continue  # Missing paths are simply not allowed.
        try:
            if not os.path.isdir(path):
                access &= _FILE_RIGHTS
            rule = _PathBeneath(access & handled, fd)
            check(libc.syscall(ctypes.c_long(_SYS_ADD_RULE), ctypes.c_int(ruleset),
                               ctypes.c_int(_RULE_PATH_BENEATH), ctypes.byref(rule),
                               ctypes.c_uint32(0)), f"landlock_add_rule({path})")
        finally:
            os.close(fd)
    check(libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(NO_NEW_PRIVS)")
    check(libc.syscall(ctypes.c_long(_SYS_RESTRICT_SELF), ctypes.c_int(ruleset),
                       ctypes.c_uint32(0)), "landlock_restrict_self")
    os.close(ruleset)


# ---------------------------------------------------------------------------
# Python worker: a persistent kernel that talks JSON lines with the app.
# ---------------------------------------------------------------------------
IDLE_EXIT_SECONDS = 30 * 60  # A worker left idle this long (closed tab) exits by itself.


def _python_worker(config) -> None:
    import base64
    import select

    # Keep the protocol on private descriptors; point 0/1/2 at /dev/null so output
    # from os.system or C code cannot corrupt the protocol.
    proto_in, proto_out = os.dup(0), os.dup(1)
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    inp = os.fdopen(proto_in, "r", encoding="utf-8")
    out = os.fdopen(proto_out, "w", encoding="utf-8")

    def send(message):
        out.write(json.dumps(message) + "\n")
        out.flush()

    def ask(prompt, system="You are a helpful assistant.", max_tokens=1024, history=None):
        """Ask the selected model. The app makes the call, so the key never enters this process."""
        send({"type": "ask", "prompt": str(prompt), "system": str(system),
              "max_tokens": int(max_tokens), "history": list(history or [])})
        reply = json.loads(inp.readline())
        if reply.get("error"):
            raise RuntimeError(reply["error"])
        return reply["text"]

    # Load Corinthian's runner while the app folder is still readable, then lock down.
    # Importing code_workspace must not read Streamlit secrets (nothing it imports does
    # at import time), so no secret is in this process's memory.
    sys.path[:] = config["sys_path"] + [config["app_dir"]]
    try:
        import code_workspace
        code_workspace.ask = ask  # run_code's error suggestions and cells' ask() use this
        ns = code_workspace.fresh_namespace()
        restrict(config["read"], config["write"])
    except Exception as exc:
        send({"type": "fatal", "error": str(exc)})
        return
    sys.path[:] = config["sys_path"]
    send({"type": "ready"})

    def encode(kind, data):
        if kind == "image":
            return kind, base64.b64encode(data).decode()
        if kind != "value":
            return kind, data
        pd = sys.modules.get("pandas")
        if pd is not None and isinstance(data, (pd.DataFrame, pd.Series)):
            frame = data.to_frame() if isinstance(data, pd.Series) else data
            return kind, {"table": frame.head(1000).to_json(orient="split", date_format="iso",
                                                            default_handler=str)}
        if isinstance(data, str):
            return kind, {"str": data}
        return kind, {"repr": repr(data)}

    while True:
        ready, _, _ = select.select([inp], [], [], IDLE_EXIT_SECONDS)
        if not ready:
            return
        line = inp.readline()
        if not line:
            return  # The app closed the pipe.
        request = json.loads(line)
        try:
            outputs = code_workspace.run_code(request["code"], ns)
        except BaseException as exc:  # run_code catches Exception; this covers exit() in a cell.
            outputs = [("error", f"{type(exc).__name__}: {exc}")]
        send({"type": "result", "outputs": [encode(k, d) for k, d in outputs]})


def main() -> None:
    config = json.loads(sys.argv[1])
    if config["mode"] == "python":
        _python_worker(config)
        return
    try:
        restrict(config["read"], config["write"])
    except OSError as exc:
        print(f"Sandbox unavailable: {exc}", file=sys.stderr)
        sys.exit(SANDBOX_UNAVAILABLE_EXIT)
    os.execv(config["argv"][0], config["argv"])


# ---------------------------------------------------------------------------
# App side: used by code_workspace.py inside the Streamlit app.
# ---------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
SANDBOX_SCRIPT = os.path.abspath(__file__)
CELL_TIMEOUT = 120  # seconds of run time per cell (time spent waiting on ask() is not counted)
OFF_MESSAGE = ("Code cells cannot run on this server: it does not support the sandbox "
               "(Linux Landlock) that keeps student code away from the app's API key.")
# Only these variables from the app's environment reach a cell. Everything else (API keys,
# Streamlit secrets copied into the environment, host tokens such as GITHUB_TOKEN) is dropped.
ENV_ALLOWLIST = {"PATH", "LANG", "LANGUAGE", "TZ", "TERM", "LD_LIBRARY_PATH", "R_HOME"}


def available() -> bool:
    return landlock_abi() >= 1


def _secret_values():
    """Every secret value (8+ characters) the app knows, so none can slip into a cell."""
    values = []
    try:
        import streamlit as st
        values += [str(v) for v in st.secrets.values() if not isinstance(v, dict)]
    except Exception:  # no secrets file
        pass
    from review_agent import get_openai_api_key
    values.append(get_openai_api_key() or "")
    return [v for v in values if len(v) >= 8]


def redact(text: str) -> str:
    for value in _secret_values():
        text = text.replace(value, "[hidden]")
    return text


def _secret_files():
    """Every place Streamlit may read secrets from. None may be readable by a cell."""
    files = [os.path.join(APP_DIR, ".streamlit", "secrets.toml"),
             os.path.expanduser("~/.streamlit/secrets.toml")]
    try:
        import streamlit as st
        files += list(st.get_option("secrets.files") or [])
    except Exception:
        pass
    return [os.path.realpath(os.path.expanduser(f)) for f in files]


def _is_within(path, parent):
    path, parent = os.path.realpath(path), os.path.realpath(parent)
    return path == parent or path.startswith(parent.rstrip("/") + "/")


def _safe(paths):
    """Keep existing paths that are not inside the app folder and contain no secrets file."""
    blocked = [APP_DIR] + _secret_files()
    keep = {os.path.realpath(p) for p in paths
            if p and os.path.exists(p) and not _is_within(p, APP_DIR)
            and not any(_is_within(b, p) for b in blocked)}
    return sorted(keep)


_R_PATHS = None


def _r_library_paths():
    """R's home and library folders (fixed code, run once without student input)."""
    global _R_PATHS
    if _R_PATHS is None:
        import shutil
        import subprocess
        _R_PATHS = []
        rscript = shutil.which("Rscript")
        if rscript:
            try:
                out = subprocess.run([rscript, "-e", 'cat(R.home(), .libPaths(), sep="\\n")'],
                                     capture_output=True, text=True, timeout=30).stdout
                _R_PATHS = [line.strip() for line in out.splitlines() if line.strip()]
            except Exception:
                pass
    return _R_PATHS


def _worker_sys_path():
    """The app's import path minus the app folder, so cells can import pandas, numpy, ..."""
    return _safe([p for p in sys.path if p and os.path.isdir(p)])


def _read_paths():
    system = ["/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc"]
    python = [sys.prefix, sys.base_prefix, sys.exec_prefix]
    return _safe(system + python + _worker_sys_path() + _r_library_paths())


def _write_paths(workdir):
    return [workdir, "/dev/null", "/dev/zero", "/dev/urandom", "/dev/random"]


def child_env(workdir):
    """A minimal environment for a cell: no secrets, pointed at the session's scratch folder."""
    values = _secret_values()
    env = {k: v for k, v in os.environ.items()
           if (k in ENV_ALLOWLIST or k.startswith("LC_")) and not any(val in v for val in values)}
    os.makedirs(os.path.join(workdir, "Rlib"), exist_ok=True)
    env.update(HOME=workdir, TMPDIR=workdir, MPLCONFIGDIR=workdir, MPLBACKEND="Agg",
               R_LIBS_USER=os.path.join(workdir, "Rlib"), PYTHONDONTWRITEBYTECODE="1")
    return env


def command(argv, workdir):
    """The command that runs argv (e.g. Rscript cell.R) inside the sandbox."""
    config = {"mode": "exec", "read": _read_paths(), "write": _write_paths(workdir), "argv": argv}
    return [sys.executable, "-I", SANDBOX_SCRIPT, json.dumps(config)]


class _ReprText:
    """A value from the worker, shown with repr() exactly as it was in the worker."""

    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return self.text


class PythonKernel:
    """A sandboxed Python worker that keeps variables between cells, like Jupyter."""

    def __init__(self, workdir):
        import subprocess
        config = {"mode": "python", "read": _read_paths(), "write": _write_paths(workdir),
                  "sys_path": _worker_sys_path(), "app_dir": APP_DIR}
        self.proc = subprocess.Popen(
            [sys.executable, "-I", SANDBOX_SCRIPT, json.dumps(config)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", bufsize=1, cwd=workdir, env=child_env(workdir))
        message = self._read(timeout=60)
        if not message or message.get("type") != "ready":
            self.close()
            raise RuntimeError((message or {}).get("error") or "Python did not start.")

    def alive(self):
        return self.proc.poll() is None

    def _send(self, message):
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def _read(self, timeout):
        import select
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
        if not ready:
            raise TimeoutError
        line = self.proc.stdout.readline()
        return json.loads(line) if line else None

    def run(self, code, ask, timeout=CELL_TIMEOUT):
        """Run one cell, answering its ask() requests with the app's ask()."""
        import time
        self._send({"code": code})
        remaining = timeout
        while True:
            started = time.monotonic()
            message = self._read(timeout=max(remaining, 0))
            if message is None:
                raise RuntimeError(f"Python stopped unexpectedly (exit code {self.proc.poll()}).")
            if message["type"] == "result":
                return message["outputs"]
            remaining -= time.monotonic() - started  # waiting on ask() below is not counted
            try:
                reply = {"text": ask(message["prompt"], system=message["system"],
                                     max_tokens=message["max_tokens"], history=message["history"])}
            except Exception as exc:
                reply = {"error": redact(f"{type(exc).__name__}: {exc}")}
            self._send(reply)

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


def _decode(kind, data):
    """Turn a worker output back into what code_workspace.render_output expects."""
    import base64
    if kind == "image":
        return kind, base64.b64decode(data)
    if kind != "value":
        return kind, data
    if "table" in data:
        import io
        import pandas as pd
        return kind, pd.read_json(io.StringIO(data["table"]), orient="split")
    if "str" in data:
        return kind, data["str"]
    return kind, _ReprText(data["repr"])


def run_python(src, workdir, ask):
    """Run one Python cell in this session's sandboxed worker; same outputs as run_code."""
    import streamlit as st
    if not available():
        return [("error", OFF_MESSAGE)]
    kernel = st.session_state.get("py_kernel")
    try:
        if kernel is None or not kernel.alive():
            kernel = st.session_state["py_kernel"] = PythonKernel(workdir)
        raw = kernel.run(src, ask)
    except TimeoutError:
        stop_python_kernel()
        return [("error", f"Python cell timed out after {CELL_TIMEOUT} seconds. "
                          "Python was restarted, so earlier variables are gone.")]
    except Exception as exc:
        stop_python_kernel()
        return [("error", f"{exc} Python was restarted, so earlier variables are gone.")]
    return [_decode(kind, data) for kind, data in raw]


def stop_python_kernel():
    import streamlit as st
    kernel = st.session_state.pop("py_kernel", None)
    if kernel is not None:
        kernel.close()


if __name__ == "__main__":
    main()
