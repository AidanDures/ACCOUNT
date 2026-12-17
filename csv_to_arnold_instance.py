# Learn constraints from a CSV with ARNOLD, giving ARNOLD typed tensors.
# Inputs include the dimensions, attributes, the dimensions attached to each attribute (ARNOLD does not automatically
# discover functional dependencies), a "scale" parameter so that non-integer inputs are compatible

# INPUT:
CSV_FILE = r""
DIMS = ["AppointmentID", "StaffID","Week","Day","Time","ClinicName"]             # columns indexing the decision variable
VALUE_COL = "Val"               # decision value of each combination; None = every row
                                     # present has value 1 (e.g. one row per assignment)
SOLUTION_COL = None                  # column naming the solution; None = one solution
ATTRS = { 
    "DurationHours":{"dims":["AppointmentID"],"encoding":"value","scale":4},   
    "StaffBand":{"dims":["StaffID"],"encoding":"value","scale":4},                                                # attribute -> the DIMS it depends on, and encoding
    "MinBand": {"dims": ["AppointmentID"], "encoding": "value", "scale": 4},
    "WeeklyHours":   {"dims": ["StaffID"], "encoding": "value","scale":4},
    "ClinicType":    {"dims": ["ClinicName"], "encoding": "onehot"},
    "BoothRequirement":    {"dims": ["AppointmentID"], "encoding": "onehot"}
}
DIM_ORDER = "appearance"             # label order on each axis: "appearance" or "sorted"
LB, UB = None, None                  # value domain for a one-hot X; None = observed min/max
ADD_ONE = True                       # add the constant ONE (so "<= 1" can be learned)

NUM_SUM = 1                          # ARNOLD: max number of terms in a constraint
NUM_PROD = 2                         # ARNOLD: max tensors multiplied in a term
NEGATION = 0                         # ARNOLD: allow negated tensors in terms
NEG_Z = 1                            # ARNOLD: also learn ">=" (as -LHS <= -Z)
MZN_FILE = None                      # e.g. "arnold_model.mzn": also write ARNOLD's MiniZinc
# ===========================================================================================

import contextlib
import io
import os
import sys
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "arnold"))
import helper   # noqa: E402  (ARNOLD, unchanged)
import arnold   # noqa: E402  (ARNOLD, unchanged)

X_NAME = "X"
ONE_NAME = "ONE"


# --- small helpers -------------------------------------------------------------------------

def _blank(v):
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip())


def _sort_key(x):
    """Numbers (and numeric-looking text) in numeric order first, then text; "001" and "1"
    stay distinct labels."""
    try:
        d = Decimal(str(x))
        if d.is_finite():
            return (0, d, str(x))
    except InvalidOperation:
        pass
    return (1, Decimal(0), str(x))


def _to_int(v, scale, what):
    """Exact conversion text -> int after multiplying by scale; refuses to round."""
    try:
        d = Decimal(str(v).strip()) * Decimal(str(scale))
    except InvalidOperation:
        raise ValueError(f"{what}: {v!r} is not a number") from None
    if not d.is_finite() or d != d.to_integral_value():
        raise ValueError(f"{what}: {v!r} x scale {scale} = {d} is not a whole number "
                         f"(ARNOLD needs integers; set a larger 'scale')")
    return int(d)


# --- step 1: read the CSV and check the settings --------------------------------------------

def _read(csv_file, dims, value_col, solution_col, attrs):
    if isinstance(csv_file, pd.DataFrame):
        df = csv_file.copy().astype(object)
    else:
        # all as text: labels keep their exact spelling; only empty fields are missing
        df = pd.read_csv(csv_file, dtype=str, keep_default_na=False, na_values=[""])
    strip = lambda x: x.strip() if isinstance(x, str) else x
    df = df.map(strip) if hasattr(df, "map") else df.applymap(strip)   # pandas < 2.1: applymap
    if value_col is None:                  # every row is a present combination, with value 1
        value_col = "_present"
        if value_col in df.columns:
            raise ValueError("VALUE_COL=None needs the CSV not to have a '_present' column")
        df[value_col] = "1"

    dims = list(dims)
    if not dims:
        raise ValueError("DIMS: at least one dimension column is needed")
    if len(set(dims)) != len(dims):
        raise ValueError(f"DIMS has repeated columns: {dims}")
    roles = dims + [value_col] + ([solution_col] if solution_col else [])
    if len(set(roles)) != len(roles):
        raise ValueError("DIMS, VALUE_COL and SOLUTION_COL must be different columns")
    for a in attrs:
        if a in roles:
            raise ValueError(f"attribute {a!r} is also used as a dimension/value/solution column")
    missing = [c for c in roles + list(attrs) if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in the CSV: {missing} (CSV has {list(df.columns)})")
    return df, value_col


def _check_settings(df, dims, value_col, solution_col, attrs):

    for a, spec in attrs.items():
        if not isinstance(spec, dict) or "dims" not in spec or "encoding" not in spec:
            raise ValueError(f"ATTRS[{a!r}] must be a dict with 'dims' and 'encoding'")
        bad = [d for d in spec["dims"] if d not in dims]
        if bad:
            raise ValueError(f"ATTRS[{a!r}]: {bad} are not in DIMS {dims}")
        if len(set(spec["dims"])) != len(spec["dims"]):
            raise ValueError(f"ATTRS[{a!r}]: repeated dimensions {spec['dims']}")
        if spec["encoding"] not in ("value", "onehot"):
            raise ValueError(f"ATTRS[{a!r}]: encoding must be 'value' or 'onehot'")
        unknown = set(spec) - {"dims", "encoding", "scale"}
        if unknown:
            raise ValueError(f"ATTRS[{a!r}]: unknown keys {sorted(unknown)}")

    # every row must say where it is: dimension labels (and solution) may not be blank
    for c in dims + ([solution_col] if solution_col else []):
        blank = df[c].map(_blank)
        if blank.any():
            raise ValueError(f"column {c!r} is blank in {int(blank.sum())} row(s) "
                             f"(first: CSV row {int(blank.idxmax()) + 2})")


# --- step 2: label -> index for each dimension ----------------------------------------------

def _label_maps(df, dims, dim_order):
    if dim_order not in ("appearance", "sorted"):
        raise ValueError("DIM_ORDER must be 'appearance' or 'sorted'")
    maps = {}
    for d in dims:
        labels = list(pd.unique(df[d]))                  # order of first appearance
        if dim_order == "sorted":
            labels = sorted(labels, key=_sort_key)
        maps[d] = {lab: i for i, lab in enumerate(labels)}
    return maps


# --- step 3: the decision tensor, one per solution -------------------------------------------

def _decision_tensors(df, dims, value_col, solution_col, maps, lb, ub):
    shape = tuple(len(maps[d]) for d in dims)
    has_val = ~df[value_col].map(_blank)
    n_blank = int((~has_val).sum())
    rows = df[has_val]
    vals = np.array([_to_int(v, 1, f"{value_col} (CSV row {i + 2})")
                     for i, v in zip(rows.index, rows[value_col])], dtype=np.int64)
    sol_col = rows[solution_col] if solution_col else pd.Series("0", index=rows.index)
    sol_labels = list(pd.unique(sol_col)) if len(rows) else []
    if not sol_labels:
        raise ValueError(f"no rows with a value in {value_col!r}")

    # domain: 0/1 -> plain tensor; anything else -> one-hot over [LB, UB]
    lo = int(vals.min()) if lb is None else int(lb)
    hi = int(vals.max()) if ub is None else int(ub)
    if (vals < lo).any() or (vals > hi).any():
        raise ValueError(f"values of {value_col!r} lie outside LB..UB = {lo}..{hi}")
    onehot = not (lo >= 0 and hi <= 1)

    idx = tuple(rows[d].map(maps[d]).to_numpy(dtype=int) for d in dims)
    sol_idx = sol_col.map({s: k for k, s in enumerate(sol_labels)}).to_numpy(dtype=int)

    # each (solution, cell) may have at most one row
    counts = np.zeros((len(sol_labels),) + shape, dtype=int)
    np.add.at(counts, (sol_idx,) + idx, 1)
    if (counts > 1).any():
        s, *cell = np.argwhere(counts > 1)[0]
        lab = {d: list(maps[d])[i] for d, i in zip(dims, cell)}
        raise ValueError(f"solution {sol_labels[s]!r} has {counts[(s, *cell)]} rows for {lab}")
    n_missing = int((counts == 0).sum())

    if onehot:
        X = np.zeros((len(sol_labels),) + shape + (hi - lo + 1,), dtype=np.int64)
        X[(sol_idx,) + idx + (vals - lo,)] = 1          # missing cells: all zeros
    else:
        X = np.zeros((len(sol_labels),) + shape, dtype=np.int64)
        X[(sol_idx,) + idx] = vals                       # missing cells: 0
    return dict(X=X, shape=shape, onehot=onehot, lo=lo, hi=hi, sol_labels=sol_labels,
                n_missing=n_missing, n_blank=n_blank)


# --- step 4: one tensor per attribute --------------------------------------------------------

def _attr_tensor(df, a, spec, dims, maps):
    deps = [d for d in dims if d in spec["dims"]]        # axes in DIMS order
    scale = spec.get("scale", 1)
    rows = df[~df[a].map(_blank)].copy()
    if rows.empty:
        raise ValueError(f"attribute {a!r} is blank everywhere")
    if spec["encoding"] == "value":
        # compare as numbers, so "1.5" and "1.50" are the same value
        rows[a] = [_to_int(v, scale, f"attribute {a!r} (CSV row {i + 2})")
                   for i, v in zip(rows.index, rows[a])]

    # the attribute must be determined by its dimensions: one value per combination
    if deps:
        n = rows.groupby(deps, sort=False)[a].nunique()
        if (n > 1).any():
            key = n.index[(n > 1).argmax()]
            key = key if isinstance(key, tuple) else (key,)
            vals = sorted(set(rows[(rows[deps] == pd.Series(key, index=deps)).all(axis=1)][a]))
            raise ValueError(f"attribute {a!r} is not determined by {deps}{' (values after scale)' if spec['encoding'] == 'value' else ''}: "
                             f"{dict(zip(deps, key))} has values {vals}")
        first = rows.drop_duplicates(deps)
    else:
        if rows[a].nunique() > 1:
            raise ValueError(f"attribute {a!r} has dims [] but takes "
                             f"{rows[a].nunique()} different values")
        first = rows.iloc[:1]

    shape = [len(maps[d]) for d in deps]
    if deps:
        pos = [tuple(maps[d][r] for d, r in zip(deps, row))
               for row in first[deps].itertuples(index=False)]
    else:
        pos = [()] * len(first)                          # (a DataFrame with no columns yields no rows)
    n_combos = int(np.prod(shape)) if shape else 1
    if spec["encoding"] == "value":
        T = np.zeros(shape, dtype=np.int64)
        for p, v in zip(pos, first[a]):
            T[p] = v                                      # already scaled to an int
        return dict(tensor=T, deps=deps, categories=None, n_unset=n_combos - len(pos))
    # one-hot: an extra axis for the attribute's distinct values
    cats = sorted(pd.unique(first[a]), key=_sort_key)
    c_idx = {c: k for k, c in enumerate(cats)}
    T = np.zeros(shape + [len(cats)], dtype=np.int64)
    for p, v in zip(pos, first[a]):
        T[p + (c_idx[v],)] = 1
    return dict(tensor=T, deps=deps, categories=cats, n_unset=n_combos - len(pos))


# --- step 5: assemble ARNOLD's inputs --------------------------------------------------------

def build_arnold_inputs(csv_file, dims, value_col, solution_col=None, attrs=None,
                        dim_order="appearance", lb=None, ub=None, add_one=True, verbose=True):
    attrs = dict(attrs or {})
    df, value_col = _read(csv_file, dims, value_col, solution_col, attrs)
    dims = list(dims)
    _check_settings(df, dims, value_col, solution_col, attrs)
    maps = _label_maps(df, dims, dim_order)
    dec = _decision_tensors(df, dims, value_col, solution_col, maps, lb, ub)

    # dimension ids: DIMS first, then X's value axis, then each one-hot attribute's axis
    lengths = [len(maps[d]) for d in dims]
    axis_names = list(dims)
    x_dims = list(range(len(dims)))
    if dec["onehot"]:
        x_dims.append(len(lengths))
        lengths.append(dec["hi"] - dec["lo"] + 1)
        axis_names.append(f"{value_col} value")

    names, dimensions, fixed, attr_info = [X_NAME], [x_dims], {}, {}
    for a, spec in attrs.items():
        name = str(a)
        if name == X_NAME or (add_one and name == ONE_NAME):
            raise ValueError(f"attribute name {name!r} is reserved (decision tensor / ONE)")
        info = _attr_tensor(df, a, spec, dims, maps)
        a_dims = [dims.index(d) for d in info["deps"]]
        if info["categories"] is not None:
            a_dims.append(len(lengths))
            lengths.append(len(info["categories"]))
            axis_names.append(f"{a} value")
        names.append(name)
        dimensions.append(a_dims)
        T = info["tensor"]
        fixed[name] = int(T) if T.ndim == 0 else T.tolist()
        attr_info[name] = dict(info, encoding=spec["encoding"], scale=spec.get("scale", 1))
    if add_one:
        names.append(ONE_NAME)
        dimensions.append([])
        fixed[ONE_NAME] = 1

    # one example per solution; dict order = `names` = order of `dimensions`
    examples = []
    for X in dec["X"]:
        ex = {X_NAME: X.tolist()}
        ex.update(fixed)
        examples.append(ex)
    inputs = names[1:]

    if any(n == 0 for n in lengths):
        raise ValueError(f"an axis has length 0: {dict(zip(axis_names, lengths))}")

    out = dict(examples=examples, inputs=inputs, names=names, dimensions=dimensions,
               lengths=lengths, axis_names=axis_names, maps=maps, dims=dims,
               decision=dict((k, v) for k, v in dec.items() if k != "X"),
               attrs=attr_info, value_col=value_col)
    if verbose:
        _describe(out)
    return out


def _describe(inp):
    dec = inp["decision"]
    print("Axes (dimension id: name, length): " + ", ".join(
        f"{i}: {n} ({l})" for i, (n, l) in enumerate(zip(inp["axis_names"], inp["lengths"]))))
    print(f"{len(inp['examples'])} solution(s) -> {len(inp['examples'])} ARNOLD example(s)")
    kind = (f"one-hot: index k of the last axis = value {dec['lo']}+k "
            f"({dec['lo']}..{dec['hi']})" if dec["onehot"] else "0/1 values")
    print("Tensors given to ARNOLD:")
    for n, d in zip(inp["names"], inp["dimensions"]):
        idx = ", ".join(inp["axis_names"][i] for i in d)
        what = ("decision, " + kind if n == X_NAME else
                "constant 1" if n == ONE_NAME else
                f"attribute, {inp['attrs'][n]['encoding']}")
        print(f"  {n}[{idx}]  dims {d}  ({what})")
    if dec["n_missing"]:
        print(f"  note: {dec['n_missing']} (solution, cell) combinations have no row -> "
              f"{'all zeros' if dec['onehot'] else '0'}")
    if dec["n_blank"]:
        print(f"  note: {dec['n_blank']} row(s) with a blank {inp['value_col']!r} were treated "
              f"as not present")
    for n, info in inp["attrs"].items():
        if info["n_unset"] and info["deps"]:
            print(f"  note: {n}: {info['n_unset']} combination(s) of {info['deps']} never "
                  f"appear in the CSV -> 0")
        if info["categories"] is not None:
            print(f"  {n} values (index 0..): {info['categories']}")
    print()


# --- step 6: run ARNOLD ----------------------------------------------------------------------

def _key(c):
    return repr((c.E, c.EM, c.ES, c.F, c.FM, c.FS, c.Z, c.ZM, c.negZ))


def learn_arnold(inp, num_sum=1, num_prod=2, negation=0, neg_z=1):
    """One call to ARNOLD's own learn(), exactly as ARNOLD runs; nothing added or removed."""
    props = helper.tensor_properties(inp["examples"], inp["inputs"], inp["dimensions"])
    return arnold.learn(inp["examples"], inp["inputs"], props, inp["dimensions"],
                        inp["lengths"], num_sum, num_prod, 0, negation, neg_z)


# --- step 7: print the result ----------------------------------------------------------------

def arnold_notation(c):
    """The constraint exactly as ARNOLD prints it (Node.prettyPrint)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        c.prettyPrint()
    return buf.getvalue().strip()


def readable(c, inp):
    """The same constraint with tensor and axis names. ARNOLD's meaning
    (Node.satisfiesConstraint / helper.compareTensorsLE): each term is the product of its
    tensors (joined on shared dimension ids), summed over the listed ids; the comparison
    must hold for every value of the ids the left-hand side keeps and, independently, of
    every id of the right-hand side. An id summed on the left that also appears on the right
    is therefore a *separate* index on the right; it is shown primed (Appt')."""
    names, dims, ax = inp["names"], inp["dimensions"], inp["axis_names"]
    terms = list(zip(c.E, c.EM, c.ES)) + list(zip(c.F, c.FM, c.FS))
    summed = set()
    for _, _, sums in terms:
        summed |= set(sums)

    def ref(t, mask, prime=()):
        idx = ", ".join(ax[i] + ("'" if i in prime else "") for i in mask)
        s = names[t] + (f"[{idx}]" if mask else "")
        return s + (" (sliced)" if list(mask) != list(dims[t]) else "")

    def term(ts, masks, sums):
        prod = " * ".join(ref(t, m) for t, m in zip(ts, masks))
        return f"SUM over {', '.join(ax[i] for i in sums)} of ({prod})" if sums else prod

    free = set()                                   # ids the left-hand side keeps
    for ts, masks, sums in terms:
        used = set()
        for m in masks[:len(ts)]:
            used |= set(m)
        free |= used - set(sums)
    rhs_ids = list(c.ZM)
    quant = [ax[i] for i in sorted(free | (set(rhs_ids) - summed))]
    quant += [ax[i] + "'" for i in sorted(set(rhs_ids) & summed)]
    pos = [term(t, m, s) for t, m, s in zip(c.E, c.EM, c.ES)]
    neg = [term(t, m, s) for t, m, s in zip(c.F, c.FM, c.FS)]
    z = ref(c.Z, c.ZM, prime=summed)

    if not pos and not neg:
        body = f"{z} <= 0" if c.negZ else f"0 <= {z}"
    elif c.negZ and neg and not pos:
        body = " + ".join(neg) + f"  >=  {z}"
    elif not c.negZ and pos and not neg:
        body = " + ".join(pos) + f"  <=  {z}"
    else:
        lhs = " + ".join(pos) if pos else "0"
        lhs += "".join(f" - {n}" for n in neg)
        body = f"{lhs}  <=  {'-' if c.negZ else ''}{z}"
    return (f"for all {', '.join(quant)}:  " if quant else "") + body


def print_constraints(constraints, inp):
    letters = ", ".join(f"{chr(65 + i)}={n}" for i, n in enumerate(inp["names"]))
    print(f"ARNOLD learned {len(constraints)} constraint(s)")
    print(f"(ARNOLD notation: {letters}; [..] = dimension ids kept, SUM[..] = ids summed over, "
          f"'<= -Z' is a >= constraint; ids: "
          + ", ".join(f"{i}={n}" for i, n in enumerate(inp["axis_names"])) + ")\n")
    for c in constraints:
        note = ("   (ARNOLD always adds this for decision tensors)"
                if not c.E and not c.F and inp["names"][c.Z] == X_NAME and not c.negZ else "")
        print(f"  {arnold_notation(c)}")
        print(f"      {readable(c, inp)}{note}")
    print()


def write_minizinc(constraints, inp, path):
    """ARNOLD's own MiniZinc writer (helper.createMzn). Index letters a, b, ... are the
    dimension ids 0, 1, ...; it ignores slices (none with slicing off)."""
    folder, file = os.path.split(os.path.abspath(path))
    stem = file[:-4] if file.endswith(".mzn") else file
    with contextlib.redirect_stdout(io.StringIO()):
        helper.createMzn(constraints, folder, stem, inp["inputs"],
                         {n: None for n in inp["names"]}, inp["dimensions"], inp["lengths"])
    print(f"MiniZinc model written to {os.path.join(folder, stem + '.mzn')} "
          f"(index letters: " + ", ".join(f"{chr(97 + i)}={n}" for i, n in
                                          enumerate(inp["axis_names"])) + ")")


def main():
    inp = build_arnold_inputs(CSV_FILE, DIMS, VALUE_COL, SOLUTION_COL, ATTRS,
                              DIM_ORDER, LB, UB, ADD_ONE)
    constraints = learn_arnold(inp, NUM_SUM, NUM_PROD, NEGATION, NEG_Z)
    print_constraints(constraints, inp)
    if MZN_FILE:
        write_minizinc(constraints, inp, MZN_FILE)
    return constraints, inp


if __name__ == "__main__":
    main()
