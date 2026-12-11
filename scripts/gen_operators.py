#!/usr/bin/env python
"""
gen_operators.py — generate Python compact-derivative operator coefficients
from the authoritative Dendro C++ source.

The Dendro factory (`derivs_factory.h`) registers ~373 operators by string name,
each bound to a `create<NAME>_Diagonals()` function whose body is a regular block
of `double x = <expr>;` assignments followed by the P/Q interior + boundary vector
literals (the C++ `MatrixDiagonalEntries`). This structure maps 1:1 onto the Python
`Lmat/Rmat = [interior, [boundary_rows], (kl,ku), parity]` used in nwave/cd.py.

This script parses that C++ (plus the raw operators/ sweep headers not yet in the
factory) and emits a single JSON data file consumed by nwave/cd.py at import time.

Authoritative conventions (from src/derivatives/derivs_matrixonly.cpp):
  * P is always built with parity +1.0
  * Q parity = -1.0 for 1st-derivative operators, +1.0 for 2nd-derivative
Run: python scripts/gen_operators.py
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DENDRO = os.path.join(REPO, "Dendro-5.01-experimental")
DERIV_INC = os.path.join(DENDRO, "include", "derivatives")
DERIV_SRC = os.path.join(DENDRO, "src", "derivatives")
GENERATED = os.path.join(DERIV_INC, "generated")
FACTORY = os.path.join(DERIV_INC, "derivs_factory.h")
OPERATORS = os.path.join(REPO, "operators")
# Only the dated sweep folders: these hold r-swept variants, some of which are
# NOT registered in the Dendro factory. The "1st/2nd Derivatives" folders hold the
# already-canonically-named operators (A4_1, C6_4, ...) covered by the factory.
OPERATORS_SWEEP_DIRS = [
    "June16-A6_1st", "June19-C6_2nd", "May01-A6_2nd", "May29-A6_2nd",
]
OUT = os.path.join(REPO, "nwave", "data", "operator_coeffs.json")


# ------------------------------------------------------------------ parsing --
def _strip_comments(text):
    """Remove C/C++ comments so commented-out coeffs/rows aren't parsed."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _safe_eval(expr, symbols):
    """Evaluate a C++ double RHS against the running symbol table. D_coeffs are
    zeroed (baseline operator). Only arithmetic over known doubles is allowed."""
    expr = expr.strip()
    # D_coeffs[k] -> 0.0 (free coefficient defaults to baseline)
    expr = re.sub(r"D_coeffs\s*\[\s*\d+\s*\]", "0.0", expr)
    return float(eval(expr, {"__builtins__": {}}, symbols))


def _build_symbol_table(body):
    """Parse every `double name = expr;` in order into a numeric dict."""
    symbols = {}
    for m in re.finditer(r"\bdouble\s+(\w+)\s*=\s*(.+?);", body, re.DOTALL):
        name, rhs = m.group(1), m.group(2)
        try:
            symbols[name] = _safe_eval(rhs, symbols)
        except Exception as e:
            raise ValueError(f"cannot eval `double {name} = {rhs}`: {e}")
    return symbols


def _extract_braced(body, varname):
    """Return the substring inside the outermost {...} following `varname`."""
    m = re.search(r"\b" + re.escape(varname) + r"\b", body)
    if not m:
        return None
    i = body.index("{", m.end())
    depth = 0
    for j in range(i, len(body)):
        if body[j] == "{":
            depth += 1
        elif body[j] == "}":
            depth -= 1
            if depth == 0:
                return body[i + 1 : j]
    raise ValueError(f"unbalanced braces for {varname}")


def _split_top_level(s):
    """Split a brace-body by top-level commas (ignoring nested {} groups)."""
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch == "{":
            depth += 1; cur += ch
        elif ch == "}":
            depth -= 1; cur += ch
        elif ch == "," and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return parts


def _parse_vector(body, varname, symbols):
    """Parse a flat vector literal `varname{a, b, c}` -> [floats]."""
    inner = _extract_braced(body, varname)
    if inner is None:
        return None
    return [_safe_eval(tok, symbols) for tok in _split_top_level(inner) if tok.strip()]


def _parse_rows(body, varname, symbols):
    """Parse a vector-of-vectors `varname{{..},{..}}` -> [[floats], ...]."""
    inner = _extract_braced(body, varname)
    if inner is None:
        return None
    rows = []
    for grp in _split_top_level(inner):
        grp = grp.strip()
        if not grp:
            continue
        row_inner = grp[grp.index("{") + 1 : grp.rindex("}")]
        rows.append([_safe_eval(t, symbols) for t in _split_top_level(row_inner) if t.strip()])
    return rows


def parse_create_body(body, order):
    """Parse one create*_Diagonals body into an operator-entry dict.
    order is 1 or 2 (from the factory template arg / filename)."""
    symbols = _build_symbol_table(body)
    o = order
    P_int = _parse_vector(body, f"P{o}DiagInterior", symbols)
    Q_int = _parse_vector(body, f"Q{o}DiagInterior", symbols)
    P_bnd = _parse_rows(body, f"P{o}DiagBoundary", symbols)
    Q_bnd = _parse_rows(body, f"Q{o}DiagBoundary", symbols)
    if P_int is None or Q_int is None:
        # fall back: detect whichever order label is actually present
        for oo in (1, 2):
            if _extract_braced(body, f"P{oo}DiagInterior") is not None:
                return parse_create_body(body, oo)
        raise ValueError("no P/Q interior found (filter or CCFD body?)")
    if len(P_int) == 1:
        raise ValueError("explicit (identity-P) operator — skipped")

    def bands(v):
        k = (len(v) - 1) // 2
        return [k, k]

    return {
        "order": o,
        "P_interior": P_int,
        "P_boundary": P_bnd or [],
        "P_bands": bands(P_int),
        "P_parity": 1,
        "Q_interior": Q_int,
        "Q_boundary": Q_bnd or [],
        "Q_bands": bands(Q_int),
        "Q_parity": 1 if o == 2 else -1,
    }


# --------------------------------------------------- create-function indexing --
def _index_bodies(text):
    """Map every function whose name contains 'Diagonals' -> body string.
    A definition is a `name(...)` immediately followed by `{`; calls are ignored.
    Covers create*_Diagonals, create*DiagonalsFirstOrder, BYUDerivs*Diagonals*,
    createKimDiagonals, etc."""
    index = {}
    text = _strip_comments(text)
    for m in re.finditer(r"\b([A-Za-z_]\w*Diagonals\w*)\s*\(", text):
        name = m.group(1)
        # find the matching ')' of the argument list
        k = text.index("(", m.end() - 1)
        depth = 0
        end = None
        for j in range(k, len(text)):
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end is None:
            continue
        rest = text[end + 1 :]
        mb = re.match(r"\s*\{", rest)
        if not mb:
            continue  # a declaration or call, not a definition
        i = end + 1 + rest.index("{")
        depth = 0
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    index[name] = text[i + 1 : j]
                    break
    return index


def build_body_index():
    index = {}
    # generated headers (one create fn each)
    if os.path.isdir(GENERATED):
        for fn in os.listdir(GENERATED):
            if fn.endswith(".h"):
                with open(os.path.join(GENERATED, fn)) as f:
                    index.update(_index_bodies(f.read()))
    # inline definitions across all impl_*.cpp / derivs_*.cpp
    if os.path.isdir(DERIV_SRC):
        for cpp in sorted(os.listdir(DERIV_SRC)):
            if cpp.endswith(".cpp"):
                with open(os.path.join(DERIV_SRC, cpp)) as f:
                    index.update(_index_bodies(f.read()))
    return index


# --------------------------------------------------------- factory parsing --
def parse_factory():
    """Return (first_order, second_order) lists of (key, create_fn, n_free)."""
    with open(FACTORY) as f:
        text = _strip_comments(f.read())
    # split into the two registry function bodies
    first = re.search(r"get_first_order_registry\(\)\s*\{(.*?)\n\s*return reg", text, re.DOTALL)
    second = re.search(r"get_second_order_registry\(\)\s*\{(.*?)\n\s*return reg", text, re.DOTALL)
    line_re = re.compile(
        r'\{\s*"([^"]+)"\s*,\s*(make_\w+)\s*<([^>]*)>\s*\}')

    def parse_region(region_text):
        out = []
        for m in line_re.finditer(region_text):
            key, adapter, args = m.group(1), m.group(2), m.group(3)
            if adapter not in ("make_generic", "make_generic_coeffs"):
                continue  # skip explicit / matrix / ccfd / with_id (out of scope)
            parts = [a.strip() for a in args.split(",")]
            order = int(parts[0])
            create_fn = parts[1]
            n_free = int(parts[3]) if adapter == "make_generic_coeffs" else 0
            out.append((key, create_fn, order, n_free))
        return out

    return parse_region(first.group(1)), parse_region(second.group(1))


# ------------------------------------------------ operators/-only sweep gap --
def _synth_key(fname):
    """Synthesize a Dendro-style factory key from an operators/ filename stem.
    A6 family uses UPPERCASE-collapsed keys; others keep the filename stem."""
    stem = fname[:-2] if fname.endswith(".h") else fname
    if re.search(r"A6", stem, re.IGNORECASE):
        # match Dendro's A6 key style: uppercase, collapse `_r_060_` -> `_R060_`
        return stem.upper().replace("_R_0", "_R0")   # -> BYU_A6_2ND_R060_OP10
    return stem


def _order_from_name(name):
    n = name.lower()
    if "2nd" in n or "second" in n:
        return 2
    if "1st" in n or "first" in n:
        return 1
    return None


def ingest_operators_gap(existing_keys):
    """Parse operators/ sweep headers whose operator isn't already registered."""
    added = {"first_order": {}, "second_order": {}}
    seen_files = set()
    for d in OPERATORS_SWEEP_DIRS:
        dpath = os.path.join(OPERATORS, d)
        if not os.path.isdir(dpath):
            continue
        for fn in sorted(os.listdir(dpath)):
            if not fn.endswith(".h") or fn in seen_files:
                continue
            seen_files.add(fn)
            key = _synth_key(fn)
            order = _order_from_name(fn)
            if order is None:
                continue
            reg = "first_order" if order == 1 else "second_order"
            if key in existing_keys[reg] or key in added[reg]:
                continue
            with open(os.path.join(dpath, fn)) as f:
                bodies = _index_bodies(f.read())
            if not bodies:
                continue
            body = next(iter(bodies.values()))
            try:
                entry = parse_create_body(body, order)
            except ValueError:
                continue
            entry["source"] = "operators"
            entry["src_file"] = os.path.join(d, fn)
            added[reg][key] = entry
    return added


# ------------------------------------------------------------------- main --
def main():
    body_index = build_body_index()
    first, second = parse_factory()
    result = {"first_order": {}, "second_order": {}}
    skipped, missing = [], []

    for reg, entries in (("first_order", first), ("second_order", second)):
        for key, create_fn, order, n_free in entries:
            body = body_index.get(create_fn)
            if body is None:
                missing.append((key, create_fn))
                continue
            try:
                entry = parse_create_body(body, order)
            except Exception as e:
                skipped.append((key, f"{create_fn}: {e}"))
                continue
            entry["source"] = "dendro"
            entry["create_fn"] = create_fn
            entry["free_coeffs"] = n_free
            result[reg][key] = entry

    gap = ingest_operators_gap(result)
    for reg in ("first_order", "second_order"):
        result[reg].update(gap[reg])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1, sort_keys=True)

    print(f"wrote {OUT}")
    print(f"  first_order : {len(result['first_order'])} operators "
          f"(+{len(gap['first_order'])} from operators/)")
    print(f"  second_order: {len(result['second_order'])} operators "
          f"(+{len(gap['second_order'])} from operators/)")
    print(f"  skipped (explicit/filter/ccfd/parse): {len(skipped)}")
    for k, why in skipped:
        if "explicit" not in why:
            print(f"    SKIP {k}: {why}")
    print(f"  missing create-fn bodies: {len(missing)}")
    if missing:
        for k, fn in missing[:10]:
            print(f"    MISSING {k}: {fn}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
