"""Code Workspace: Corinthian's run_code, R output handling, and the browser bridge."""
import base64
import inspect
from types import SimpleNamespace

import browser_runtime
import code_workspace


def test_run_code_shows_prints_and_the_last_value():
    ns = {"__name__": "__main__"}
    outputs = code_workspace.run_code("x = 21\nprint('hi')\nx * 2", ns)
    assert ("text", "hi\n") in outputs and ("value", 42) in outputs
    assert code_workspace.run_code("x + 1", ns) == [("value", 22)]  # variables carry over


def test_run_code_reports_errors(monkeypatch):
    monkeypatch.setattr(code_workspace, "ask", lambda *a, **k: "SUGGESTIONS")
    outputs = code_workspace.run_code("1 / 0", {"__name__": "__main__"})
    assert outputs[0][0] == "error" and "ZeroDivisionError" in outputs[0][1]
    assert outputs[-1] == ("text", "SUGGESTIONS")


def test_r_results_become_outputs(monkeypatch):
    monkeypatch.setattr(code_workspace, "ask", lambda *a, **k: "R SUGGESTIONS")
    ok = SimpleNamespace(stdout="[1] 8\n", stderr="Warning message:\ncareful\n", returncode=0, images=[b"png"])
    assert code_workspace.run_r("mean(x)", ok) == [("text", "[1] 8\n"), ("text", "Warning message:\ncareful\n"),
                                                   ("image", b"png")]
    failed = SimpleNamespace(stdout="", stderr="Error: boom\n", returncode=1, images=[])
    assert code_workspace.run_r("stop('boom')", failed) == [("error", "Error: boom\n"), ("text", "R SUGGESTIONS")]


def test_the_browser_boot_code_compiles():
    boot = browser_runtime.PY_BOOT.format(fresh_namespace=inspect.getsource(code_workspace.fresh_namespace),
                                          run_code=inspect.getsource(code_workspace.run_code))
    compile(boot, "<pyodide boot>", "exec")


def test_browser_outputs_are_decoded_for_render_output():
    import pandas as pd
    frame = pd.DataFrame({"a": [1, 2]})
    assert browser_runtime._decode("image", base64.b64encode(b"png").decode()) == ("image", b"png")
    kind, table = browser_runtime._decode("value", {"table": frame.to_json(orient="split")})
    assert kind == "value" and table.equals(frame)
    assert browser_runtime._decode("value", {"str": "**hi**"}) == ("value", "**hi**")
    assert repr(browser_runtime._decode("value", {"repr": "np.float64(8.0)"})[1]) == "np.float64(8.0)"
