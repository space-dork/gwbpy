"""
gwbpy.reference

Plain-text documentation of gwbpy's functions, printed without Python's
help() (whose pager can freeze Blender). It uses only inspect, so it can be
used and tested outside Blender.
"""

import contextlib
import difflib
import inspect
import io
import re


def _functions():
    import gwbpy
    out = {}
    for name in gwbpy.__all__:
        obj = getattr(gwbpy, name, None)
        if callable(obj):
            out[name] = obj
    return out


def format_signature(name, fn):
    """The call signature, one parameter per line."""
    params = list(inspect.signature(fn).parameters.values())
    if not params:
        return f"{name}()"
    lines = [f"{name}("]
    for i, p in enumerate(params):
        lines.append("    " + str(p) + ("," if i < len(params) - 1 else ""))
    lines.append(")")
    return "\n".join(lines)


def describe(name, fn):
    """Signature and docstring of a function, as one piece of text."""
    doc = inspect.getdoc(fn) or "(no documentation)"
    return format_signature(name, fn) + "\n\n" + doc


def summary(fn, limit=100):
    """One-line summary: the first sentence of the docstring's first paragraph, with
    its lines joined, shortened to `limit` characters."""
    doc = inspect.getdoc(fn) or ""
    para = []
    for line in doc.strip().splitlines():
        if not line.strip():
            break
        para.append(line.strip())
    text = " ".join(para)
    cut = re.search(r"\.(\s|$)", text)
    if cut:
        text = text[:cut.start() + 1]
    if len(text) > limit:
        text = text[:limit - 3].rstrip() + "..."
    return text


def docs(function=None):
    """
    Print documentation of gwbpy's functions without using help().

    gwbpy.docs() lists every function with a one-line summary.
    gwbpy.docs("animate_pta") (or gwbpy.docs(gwbpy.animate_pta)) prints its
    signature, one parameter per line, followed by its full documentation.
    """
    funcs = _functions()
    if function is None:
        width = max(len(n) for n in funcs)
        print("gwbpy functions. gwbpy.docs('name') shows all the options of one:")
        for n, fn in funcs.items():
            print(f"  {n.ljust(width)}  {summary(fn)}")
        return None
    if callable(function):
        name = getattr(function, "__name__", repr(function))
        fn = function
    else:
        name = str(function).strip()
        if name.startswith("gwbpy."):
            name = name[len("gwbpy."):]
        fn = funcs.get(name)
        if fn is None:
            close = difflib.get_close_matches(name, list(funcs), n=3, cutoff=0.5)
            hint = (" Did you mean " + ", ".join(repr(c) for c in close) + "?") if close else ""
            raise ValueError(f"No gwbpy function called {name!r}.{hint} "
                             f"gwbpy.docs() lists them.")
    print(describe(name, fn))
    return None


def _mentions(text, word):
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(word) + r"(?![A-Za-z0-9_])", text) is not None


def self_test(verbose=True):
    """
    Checks that every exported function is documented, parameter by
    parameter, in plain ASCII, and that docs() prints what it should.
    Returns True if everything passes.
    """
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    import gwbpy
    funcs = _functions()
    missing = [n for n in gwbpy.__all__ if not callable(getattr(gwbpy, n, None))]
    check("every name in gwbpy.__all__ is a function", not missing,
          "not callable: " + ", ".join(missing) if missing else f"{len(funcs)} functions")

    no_doc = [n for n, f in funcs.items() if not (inspect.getdoc(f) or "").strip()]
    check("every function has a docstring", not no_doc,
          "missing: " + ", ".join(no_doc) if no_doc else "")

    undocumented = []
    for n, f in funcs.items():
        doc = inspect.getdoc(f) or ""
        for p in inspect.signature(f).parameters:
            if not _mentions(doc, p):
                undocumented.append(f"{n}({p})")
    check("every parameter of every function is mentioned in its docstring",
          not undocumented, ", ".join(undocumented[:12]) if undocumented else "")

    odd = {}
    for n, f in funcs.items():
        bad = sorted({c for c in (inspect.getdoc(f) or "") if ord(c) > 127})
        if bad:
            odd[n] = "".join(bad)
    check("the docstrings contain only plain ASCII characters", not odd,
          "; ".join(f"{n}: {c!r}" for n, c in odd.items()) if odd else "")

    def captured(*args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            docs(*args)
        return buf.getvalue()

    ok = False
    if "animate_pta" in funcs:
        one = captured("animate_pta")
        listing = captured()
        by_object = captured(funcs["animate_pta"])
        by_dotted = captured("gwbpy.animate_pta")
        try:
            docs("animate_pt")
            raised = False
        except ValueError as e:
            raised = "animate_pta" in str(e)
        ok = (one.startswith("animate_pta(\n") and "n_pulsars" in one and "\n)" in one
              and all(n in listing for n in funcs) and one == by_object == by_dotted
              and raised)
    check("docs() lists the functions, prints one function in full by name, dotted name "
          "or object, and suggests a close match for a typo", ok)

    sums = {n: summary(f) for n, f in funcs.items()}
    bad = [n for n, t in sums.items() if not t or len(t) > 100 or "\n" in t or "  " in t]
    check("every function has a one-line summary of at most 100 characters", not bad,
          "bad: " + ", ".join(bad) if bad else "")

    if verbose:
        print(f"{sum(results)} of {len(results)} checks passed.")
    return all(results)
