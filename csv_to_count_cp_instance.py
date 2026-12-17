# Convert a long-format table (CSV or DataFrame) into COUNT-CP `Instance` objects, so that
# each learner can read it.


import math
import numbers
import os
import warnings
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from instance import Instance

_INT64 = np.iinfo(np.int64)


# --- cell-value helpers --------------------------------------------------------------------

def _missing(v):
    """None, NaN, pd.NA, NaT and empty/whitespace strings count as missing."""
    if isinstance(v, str):
        return v.strip() == ""
    if isinstance(v, (list, tuple, set, np.ndarray)):
        return False
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _plain(x):
    """numpy scalar -> Python scalar; strings stripped; nothing else changed."""
    if isinstance(x, np.generic):
        x = x.item()
    return x.strip() if isinstance(x, str) else x


def _num(s):
    """For constants only: '3' -> 3, '3.0' -> 3, 3.0 -> 3, '3.5' -> 3.5, 'A' -> 'A'."""
    s = _plain(s)
    if isinstance(s, str):
        for t in (int, float):
            try:
                s = t(s)
                break
            except ValueError:
                pass
    if isinstance(s, float) and s.is_integer():
        return int(s)
    return s


def _sort_key(x):
    """Numbers and numeric-looking strings sort numerically, then text; ties by text,
    so distinct labels such as "001" and "1" stay distinct and ordered."""
    x = _plain(x)
    if not isinstance(x, bool):
        try:
            d = Decimal(str(x))
            if d.is_finite():
                return (0, d, str(x))
        except InvalidOperation:
            pass
    return (1, Decimal(0), str(x))


def _is_list_form(v):
    if isinstance(v, (list, tuple, set, np.ndarray)):
        return True
    if isinstance(v, str):
        s = v.strip()
        return (s.startswith("[") and s.endswith("]")) or ";" in s
    return False


def _label(x):
    """One partition label -> canonical string (numbers: '3' for 3 and 3.0)."""
    x = _plain(x)
    if isinstance(x, bool):
        raise ValueError(f"boolean partition label {x!r}")
    if isinstance(x, numbers.Real):
        if not math.isfinite(x):
            raise ValueError(f"non-finite partition label {x!r}")
        return str(int(x)) if float(x).is_integer() else str(x)
    if isinstance(x, str):
        if x[:1] in "'\"" and x[-1:] == x[:1] and len(x) >= 2:
            x = x[1:-1].strip()
        if "[" in x or "]" in x:
            raise ValueError(f"nested list in partition label {x!r}")
        return x
    raise ValueError(f"unsupported partition label {x!r}")


def _labels(v):
    """Cell feature value -> sorted tuple of distinct canonical labels."""
    if isinstance(v, (list, tuple, set, np.ndarray)):
        items = list(v)
    elif _missing(v):
        items = []
    elif isinstance(v, str):
        s = v.strip()
        if s.startswith("[") and s.endswith("]"):          # "[3, 7]" (or "[3; 7]")
            items = s[1:-1].replace(",", ";").split(";")
        elif ";" in s:                                      # "3;7"
            items = s.split(";")
        else:                                               # "3" or "Smith, J"
            items = [s]
    else:
        items = [v]
    labs = {_label(x) for x in items if not _missing(x)}
    return tuple(sorted(labs, key=_sort_key))


def _as_int(values, what, where):
    """Exact int64 conversion: missing, fractional, non-finite, boolean or out-of-range
    values are an error (strings are checked with Decimal, so nothing is rounded)."""
    out = []
    for v in np.ravel(np.asarray(values, dtype=object)):
        try:
            if _missing(v) or isinstance(v, (bool, np.bool_)):
                raise ValueError
            d = Decimal(str(_plain(v)))
            if not d.is_finite() or d != d.to_integral_value():
                raise ValueError
            n = int(d)
            if not _INT64.min <= n <= _INT64.max:
                raise ValueError
        except (InvalidOperation, ValueError, TypeError):
            raise ValueError(f"{where}: {what} must be int64 integers, found {v!r}") from None
        out.append(n)
    return np.array(out, dtype=np.int64).reshape(np.shape(values))


def _cell_name(maps, dims, flat_index, shape):
    idx = np.unravel_index(flat_index, shape)
    return {d: list(maps[d])[i] for d, i in zip(dims, idx)}


# --- reader --------------------------------------------------------------------------------

def csv_to_instances(data, dims, value_col="value", solution_col="count",
                     instance_col="instance", tensor="array", lb=None, ub=None,
                     lb_col="lb", ub_col="ub", constants=None, partitions=None,
                     ignore=(), problem_type=0, dim_order="sorted",fill_missing=None):
    if isinstance(data, (str, os.PathLike)):
        # everything as text: identifiers keep their exact spelling, integers keep full
        # precision; only empty fields are missing
        df = pd.read_csv(data, dtype=str, keep_default_na=False, na_values=[""])
    else:
        df = data.copy()
    dims = list(dims)
    if not dims:
        raise ValueError("at least one dimension column is required")
    if len(dims) != len(set(dims)):
        raise ValueError(f"dimension names must be unique: {dims}")
    if dim_order not in ("sorted", "appearance"):
        raise ValueError('dim_order must be "sorted" or "appearance"')
    if not df.columns.is_unique:
        raise ValueError(f"duplicate column names: "
                         f"{sorted(set(df.columns[df.columns.duplicated()]))}")
    roles = [instance_col, solution_col, value_col, lb_col, ub_col, *dims]
    if len(roles) != len(set(roles)):
        raise ValueError(f"column roles must have distinct names, got instance={instance_col!r}, "
                         f"solution={solution_col!r}, value={value_col!r}, lb={lb_col!r}, "
                         f"ub={ub_col!r}, dims={dims}")
    missing = [c for c in [solution_col, value_col, *dims] if c not in df.columns]
    if missing:
        raise ValueError(f"columns not found: {missing}")
    if df.empty:
        raise ValueError("input table is empty")
    df = df.reset_index(drop=True)
    if instance_col not in df.columns:
        df[instance_col] = 0
    for c in [instance_col, *dims]:
        blank = df[c].map(_missing)
        if blank.any():
            raise ValueError(f"column {c!r} is blank on {blank.sum()} row(s) "
                             f"(first: row {blank.idxmax()}); it must be filled in everywhere")
    for c in [instance_col, solution_col, *dims]:        # identifiers: no number conversion
        df[c] = df[c].map(lambda x: x if _missing(x) else _plain(x))

    # rows with a value need a solution id; rows without a value must not have one
    has_val = ~df[value_col].map(_missing)
    has_sol = ~df[solution_col].map(_missing)
    for mask, msg in ((has_val & ~has_sol, f"a value but no {solution_col!r}"),
                      (has_sol & ~has_val, f"a {solution_col!r} but no value")):
        if mask.any():
            raise ValueError(f"{mask.sum()} row(s) have {msg} (first: row {mask.idxmax()})")

    ignore = set(ignore)
    features = [c for c in df.columns if c not in set(roles) and c not in ignore]
    for arg, name in ((constants, "constants"), (partitions, "partitions")):
        if arg is not None:
            unknown = [c for c in arg if c not in features]
            if unknown:
                raise ValueError(f"{name}: {unknown} are not feature columns "
                                 f"(feature columns: {features})")
    if constants is not None and partitions is not None and set(constants) & set(partitions):
        raise ValueError(f"columns in both constants and partitions: "
                         f"{sorted(set(constants) & set(partitions))}")

    # --- classify features -------------------------------------------------------------
    def constant_problem(c):
        """None if column c is one finite real, non-list value per instance; else why not."""
        if df[c].map(_is_list_form).any():
            return "it contains list-valued entries"
        for inst_label, g in df.groupby(instance_col, sort=False, dropna=False):
            if g[c].map(_missing).any():
                return f"instance {inst_label!r} has blank entries"
            vals = {_num(v) for v in g[c]}
            if len(vals) != 1:
                return f"instance {inst_label!r} has {len(vals)} distinct values"
            v = next(iter(vals))
            if (not isinstance(v, numbers.Real) or isinstance(v, bool)
                    or not math.isfinite(v)):
                return f"instance {inst_label!r} has invalid numeric constant {v!r}"
        return None

    if constants is None:
        pool = [c for c in features if partitions is None or c not in partitions]
        constants = [c for c in pool if constant_problem(c) is None]
    else:
        for c in constants:
            why = constant_problem(c)
            if why:
                raise ValueError(f"{c!r} can't be a constant: {why}")
    if partitions is None:
        partitions = [c for c in features if c not in constants]
    constants, partitions = list(constants), list(partitions)
    # any feature in neither list is ignored and never checked

    instances = []
    groups_sorted = sorted(((_plain(l), g) for l, g in
                            df.groupby(instance_col, sort=False, dropna=False)),
                           key=lambda t: _sort_key(t[0]))
    for k, (inst_label, full_g) in enumerate(groups_sorted):
        where = f"instance {inst_label!r}"
        generated = {f"{tensor}_dim{i}" for i in range(len(dims))}
        clash = generated & set(constants)
        if clash:
            raise ValueError(f"{where}: {sorted(clash)} are reserved constant names "
                             f"(added automatically); rename those columns")

        # --- dimension labels -> 0..n-1 ---------------------------------------------------
        maps = {}
        for d in dims:
            labels = [_plain(x) for x in pd.unique(full_g[d])]   # order of first appearance
            if dim_order == "sorted":
                labels = sorted(labels, key=_sort_key)
            maps[d] = {lab: i for i, lab in enumerate(labels)}
        shape = tuple(len(maps[d]) for d in dims)
        idx_all = tuple(full_g[d].map(maps[d]).to_numpy().astype(int) for d in dims)
        flat_all = np.ravel_multi_index(idx_all, shape)

        # every cell of the grid must be described (also for test instances)
        seen = np.zeros(int(np.prod(shape)), dtype=bool)
        seen[flat_all] = True
        if not seen.all and fill_missing is None:
            raise ValueError(f"{where}: grid is incomplete, no row for cell "
                             f"{_cell_name(maps, dims, np.argmin(seen), shape)}")

        # --- solutions (rows with a blank value only describe the grid) -------------------
        val_mask = has_val.loc[full_g.index].to_numpy()
        g = full_g[val_mask]
        idx = tuple(a[val_mask] for a in idx_all)
        sol_labels = sorted((_plain(x) for x in pd.unique(g[solution_col])), key=_sort_key)
        sol_index = g[solution_col].map({s: i for i, s in enumerate(sol_labels)}) \
            .to_numpy().astype(int)
        values = _as_int(g[value_col].to_numpy(), "values", where)
        data_arr = np.zeros((len(sol_labels),) + shape, dtype=np.int64)
        data_arr[(sol_index,) + idx] = values
        counts = np.zeros(data_arr.shape, dtype=int)
        np.add.at(counts, (sol_index,) + idx, 1)
        if fill_missing is not None:
            data_arr[counts == 0] = fill_missing          # absent cell -> fill value
            bad_mask = counts > 1                          # duplicates are still an error
        else:
            bad_mask = counts != 1
        if bad_mask.any():
            bad = np.argwhere(bad_mask)[0]
            cell = {d: list(maps[d])[i] for d, i in zip(dims, bad[1:])}
            raise ValueError(f"{where}: solution {sol_labels[bad[0]]!r} has "
                             f"{counts[tuple(bad)]} rows for cell {cell} (need exactly 1)")

        # --- bounds -----------------------------------------------------------------------
        def bound(col, arg, agg, what):
            if col in full_g.columns and col not in ignore:
                vals = _as_int(full_g[col].to_numpy(), what, where)
                n = pd.Series(vals).groupby(flat_all).nunique()
                if (n > 1).any():               # every row of a cell must agree
                    raise ValueError(f"{where}: {what} differ between rows for cell "
                                     f"{_cell_name(maps, dims, n.index[(n > 1).argmax()], shape)}")
                B = np.zeros(shape, dtype=np.int64)
                B[idx_all] = vals
                return B
            if arg is not None:
                return np.full(shape, _as_int([arg], what, "argument")[0], dtype=np.int64)
            if data_arr.size == 0:
                raise ValueError(f"{where} has no solutions: give {col!r} columns or "
                                 f"lb=/ub= arguments")
            v = agg(data_arr)
            warnings.warn(f"{where}: no {what} given; using the observed value {v}. "
                          f"Give lb/ub explicitly if the true domain is wider.", stacklevel=3)
            return np.full(shape, v, dtype=np.int64)
        lbs = bound(lb_col, lb, np.min, "lower bounds")
        ubs = bound(ub_col, ub, np.max, "upper bounds")
        if (lbs > ubs).any():
            raise ValueError(f"{where}: lower bound above upper bound for cell "
                             f"{_cell_name(maps, dims, np.argmax((lbs > ubs).ravel()), shape)}")
        if data_arr.size and ((data_arr < lbs).any() or (data_arr > ubs).any()):
            raise ValueError(f"{where}: some values lie outside their bounds")

        # --- partitions: one label set per cell, the same in every row ----------------------
        labs = {}
        for c in partitions:
            try:
                labs[c] = full_g[c].map(_labels).to_numpy()   # order/duplicate-free
            except ValueError as e:
                raise ValueError(f"{where}: feature {c!r}: {e}") from None
        first = {}                                   # flat cell -> first row position
        for pos, cid in enumerate(flat_all):
            first.setdefault(cid, pos)
        for c in partitions:
            n = pd.Series(list(labs[c])).groupby(flat_all).nunique()
            if (n > 1).any():
                raise ValueError(f"{where}: feature {c!r} differs between rows for cell "
                                 f"{_cell_name(maps, dims, n.index[(n > 1).argmax()], shape)}; "
                                 f"features must be fixed input")
        consts = {c: _num(full_g[c].iloc[0]) for c in constants}
        parts = {}
        for c in partitions:
            groups = {}
            for cid in sorted(first):
                cell = (tensor,) + tuple(int(i) for i in np.unravel_index(cid, shape))
                for lab in labs[c][first[cid]]:
                    groups.setdefault(lab, []).append(cell)
            parts[c] = [sorted(groups[lab]) for lab in sorted(groups, key=_sort_key)]

        # --- build the Instance the same way instances/nurse_rostering.py does -------------
        inst = Instance(k, {"inputData": {}, "formatTemplate": {},
                            "solutions": None, "tests": {}}, problem_type)
        inst.input_data = dict(consts)
        inst.constants = dict(consts)
        inst.tensors_dim = {tensor: shape}
        for i, n in enumerate(shape):
            inst.constants[f"{tensor}_dim{i}"] = n
        inst.var_lbs, inst.var_ubs = {tensor: lbs}, {tensor: ubs}
        inst.var_bounds = {tensor: list(zip(lbs.flatten(), ubs.flatten()))}
        inst.input_partitions = parts
        inst.input_assignments = None
        if len(data_arr):
            inst.training_data = {tensor: data_arr}
            inst.pos_data = [{tensor: s} for s in data_arr]
        else:                                        # test instance: no solutions given
            inst.training_data = inst.pos_data = None
        inst.dim_labels = {d: list(maps[d]) for d in dims}   # index i <-> original label
        inst.solution_labels = list(sol_labels)
        inst.instance_label = inst_label
        instances.append(inst)
    return instances


# --- writer --------------------------------------------------------------------------------

def instances_to_csv(instances, path=None, dims=None, value_col="value",
                     solution_col="count", instance_col="instance"):
    """Inverse: write Instance objects to the long format above (handy as a template).
    Uses the original instance, dimension and solution labels when the instance came from
    csv_to_instances; partitions are always written in list form ("[0]", "[0, 3]", "[]")
    so they are read back as partitions. Cells are written in tensor-index order: read
    the file back with dim_order="appearance" to keep exactly the same axes."""
    rows = []
    for inst in instances:
        if len(inst.tensors_dim) != 1:
            raise ValueError(f"instance {inst.number}: {len(inst.tensors_dim)} tensors "
                             f"({list(inst.tensors_dim)}); only one is supported")
        name = list(inst.tensors_dim)[0]
        shape = tuple(inst.tensors_dim[name])
        where = f"instance {getattr(inst, 'instance_label', inst.number)!r}"
        dim_labels = getattr(inst, "dim_labels", None)
        dnames = (list(dims) if dims else list(dim_labels) if dim_labels
                  else ["row", "col"] if len(shape) == 2
                  else [f"dim{i}" for i in range(len(shape))])
        if len(dnames) != len(shape) or len(set(dnames)) != len(dnames):
            raise ValueError(f"{where}: need {len(shape)} distinct dimension names, "
                             f"got {dnames}")
        labels = (list(dim_labels.values()) if dim_labels
                  else [list(range(n)) for n in shape])
        inst_label = getattr(inst, "instance_label", inst.number)

        # validate values and bounds before writing anything (no silent truncation)
        lbs = _as_int(inst.var_lbs[name], "lower bounds", where)
        ubs = _as_int(inst.var_ubs[name], "upper bounds", where)
        if lbs.shape != shape or ubs.shape != shape:
            raise ValueError(f"{where}: bounds shape differs from tensor shape {shape}")
        sols = ([_as_int(s, "values", where) for s in inst.training_data[name]]
                if inst.training_data is not None else [None])
        if any(s is not None and s.shape != shape for s in sols):
            raise ValueError(f"{where}: a solution's shape differs from tensor shape {shape}")

        member = {}
        for key, groups in inst.input_partitions.items():
            for gi, group in enumerate(groups):
                for (t, *cell) in group:
                    if t != name:
                        raise ValueError(f"partition {key!r} refers to tensor {t!r}; "
                                         f"only {name!r} is supported")
                    if len(cell) != len(shape) or any(
                            not isinstance(i, numbers.Integral) or isinstance(i, bool)
                            or not 0 <= i < n for i, n in zip(cell, shape)):
                        raise ValueError(f"{where}: partition {key!r} has invalid cell "
                                         f"{tuple(cell)} for shape {shape}")
                    member.setdefault((key, tuple(int(i) for i in cell)), set()).add(gi)
        generated = {f"{name}_dim{i}" for i in range(len(shape))}
        consts = {k: v for k, v in inst.constants.items()
                  if isinstance(v, numbers.Number) and k not in generated}

        reserved = {instance_col, solution_col, value_col, "lb", "ub", *dnames}
        for kind, names in (("constant", consts), ("partition", inst.input_partitions)):
            clash = reserved & set(names)
            if clash:
                raise ValueError(f"{where}: {kind} name(s) {sorted(clash)} collide with "
                                 f"the instance/solution/value/bound/dimension columns")
        both = set(consts) & set(inst.input_partitions)
        if both:
            raise ValueError(f"{where}: {sorted(both)} are both a constant and a partition")

        sol_labels = getattr(inst, "solution_labels", None) or list(range(len(sols)))
        for s, sol in enumerate(sols):
            for cell in np.ndindex(*shape):
                r = {instance_col: inst_label,
                     solution_col: sol_labels[s] if sol is not None else None}
                r.update({d: labels[i][j] for i, (d, j) in enumerate(zip(dnames, cell))})
                r[value_col] = int(sol[cell]) if sol is not None else None
                r["lb"], r["ub"] = int(lbs[cell]), int(ubs[cell])
                for key in inst.input_partitions:
                    r[key] = str(sorted(member.get((key, cell), ())))
                r.update(consts)
                rows.append(r)
    df = pd.DataFrame(rows)
    if path:
        df.to_csv(path, index=False)
    return df
