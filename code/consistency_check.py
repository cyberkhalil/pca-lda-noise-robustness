#!/usr/bin/env python3
"""Numeric consistency audit of the paper's LaTeX tables against their CSV sources.

Each number printed in a mapped table is tied to exactly one CSV row and one
CSV column by the explicit rules in TABLE_MAP; the rules were derived from the
generator scripts in code/ (quoted next to every entry).  No value is ever
matched against a pool of candidate numbers.

Buckets (every data cell of a mapped table lands in exactly one)
---------------------------------------------------------------
MATCH       printed number == CSV value (times scale) within half a unit of
            the last printed digit: 0.05 for one decimal, 0.005 for two, ...
MISMATCH    it differs by more than that
DERIVED     recomputed from the CSV rows (the Mean row of tab_mnistc) and agrees
UNVERIFIED  the mapped CSV has no source for the cell; the reason is printed
ERROR       the lookup was not exact and unique (0 or more than 1 CSV rows), or
            the table structure did not fit the map

Exit code 1 if any MISMATCH or ERROR, else 0.  The script is offline,
deterministic, prints to stdout and writes nothing.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]      # .../09_BID_Research_Paper
TABLES = ROOT / "paper" / "tables"


# ===========================================================================
# 1. Specification types
# ===========================================================================
@dataclass(frozen=True)
class Value:
    """One printed number and the CSV column it must equal.

    column    CSV column holding the value
    scale     multiplier applied before comparing (100 turns an accuracy
              fraction into a percentage)
    decimals  decimals expected in the tex (documentation; the tolerance uses
              the decimals actually printed in the table)
    label     name used in reports when a cell holds several numbers
    """
    column: str
    scale: float = 100.0
    decimals: int = 1
    label: str = ""

    @property
    def name(self) -> str:
        return self.label or self.column


@dataclass(frozen=True)
class Col:
    """One value column of a mapped table.

    header      header text as printed in the tex (used in reports)
    values      Value rules, in the order the numbers are printed in the cell
    filters     extra CSV filters, applied on top of the row filters:
                  ("column", "eq",     literal)
                  ("column", "prefix", literal)  str.startswith
                  ("column", "level",  number)   equality after round(..., 2)
                  ("column", "role",   name)     group["roles"][name]
                  ("column", "cond",   name)     group["conditions"][name]
                                                expands to the noise/level pair
    unverified  non-empty: every cell of this column is UNVERIFIED, for this reason
    """
    header: str
    values: tuple = ()
    filters: tuple = ()
    unverified: str = ""


# ===========================================================================
# 2. Explicit table -> CSV -> column map
#
#    Every entry names the generator function it was derived from.  Row rules
#    come from the table structure (label maps below), column rules from the
#    CSV columns the generator prints.
# ===========================================================================
TABLE_MAP = {
    # ------------------------------------------------------------------
    # make_extra_tables.sensor()
    # ------------------------------------------------------------------
    "tab_sensor.tex": {
        "csv": ["results_ext/sensor_noise.csv"],
        "layout": "matrix",
        "n_labels": 1,                       # cell 0 = "Setting"
        # sensor() pairs every printed setting with one config of the CSV.
        "row_map": {
            "High light": {"config": "FW4000_read0.005"},
            "Mid light": {"config": "FW1000_read0.01"},
            "Low light": {"config": "FW250_read0.02"},
            "Mid light, JPEG q=90": {"config": "FW1000_read0.01_jpeg90"},
        },
        "cols": [
            # eff_sigma is one constant per config, repeated on the four method
            # rows; pinning method="Raw (64D)" keeps the lookup exact and unique.
            Col(r"$\sigma_{\mathrm{eff}}$",
                values=(Value("eff_sigma", 1.0, 3),),
                filters=(("method", "eq", "Raw (64D)"),)),
            # methods = ["Raw (64D)", "PCA-30", "LDA-9", "PCA-30+LDA-9"]
            Col("Raw", values=(Value("acc_mean"),),
                filters=(("method", "eq", "Raw (64D)"),)),
            Col("PCA-30", values=(Value("acc_mean"),),
                filters=(("method", "eq", "PCA-30"),)),
            Col("LDA-9", values=(Value("acc_mean"),),
                filters=(("method", "eq", "LDA-9"),)),
            Col("PCA-30+LDA-9", values=(Value("acc_mean"),),
                filters=(("method", "eq", "PCA-30+LDA-9"),)),
        ],
    },

    # ------------------------------------------------------------------
    # make_extra_tables.mnistc()
    # ------------------------------------------------------------------
    "tab_mnistc.tex": {
        "csv": ["results_ext/mnist_c.csv"],
        "layout": "matrix",
        "n_labels": 1,                       # cell 0 = corruption
        # The row label (LaTeX-unescaped: canny\_edges -> canny_edges) is the
        # CSV corruption name; every corruption is a data row.
        "row_key": "corruption",
        "cols": [
            # methods = [("Raw (784D)", "Raw"), ("PCA-100", "PCA-100"),
            #            ("LDA-9 (reg=3.0)", "LDA-9"),
            #            ("PCA-100+LDA-9 (reg=0.3)", "PCA+LDA")]
            Col("Raw", values=(Value("acc"),),
                filters=(("method", "eq", "Raw (784D)"),)),
            Col("PCA-100", values=(Value("acc"),),
                filters=(("method", "eq", "PCA-100"),)),
            Col("LDA-9 (r=3)", values=(Value("acc"),),
                filters=(("method", "eq", "LDA-9 (reg=3.0)"),)),
            Col("PCA+LDA (r=0.3)", values=(Value("acc"),),
                filters=(("method", "eq", "PCA-100+LDA-9 (reg=0.3)"),)),
        ],
        # mnistc() appends pct(df[df.method == m].acc.mean()) for each method.
        "derived_rows": {"Mean": "column_mean"},
    },

    # ------------------------------------------------------------------
    # make_extra_tables.extra_data()
    # ------------------------------------------------------------------
    "tab_extra_data.tex": {
        "csv": ["results_ext/usps_summary.csv",
                "results_ext/fashion_summary.csv",
                "results_ext/yale_summary.csv",
                "results_ext/svhn_summary.csv"],
        "layout": "group_rows",              # cell 0 = dataset, cell 1 = condition
        "n_labels": 2,
        # extra_data() fixes the PCA column per dataset; Raw/LDA are the methods
        # whose name starts with "Raw" / "LDA".  Each summary CSV has the header
        # noise,level,method,mean,std and holds a single dataset.
        # The table also has an SVHN block (added after extra_data() was
        # written); svhn_summary.csv has the same header and its PCA column in
        # the table is PCA-100, so it is mapped the same way instead of being
        # left unverified.
        "groups": {
            "USPS": {"csv": "results_ext/usps_summary.csv",
                     "roles": {"pca": "PCA-30"}},
            "Fashion": {"csv": "results_ext/fashion_summary.csv",
                        "roles": {"pca": "PCA-100"}},
            "Yale": {"csv": "results_ext/yale_summary.csv",
                     "roles": {"pca": "PCA-30"}},
            "SVHN": {"csv": "results_ext/svhn_summary.csv",
                     "roles": {"pca": "PCA-100"}},
        },
        "conditions": {"Clean": ("clean", 0.0),
                       "Gaussian 0.2": ("gaussian", 0.2),
                       "Gaussian 0.3": ("gaussian", 0.3),
                       "S&P 0.2": ("saltpepper", 0.2)},
        "cols": [
            Col("Raw", values=(Value("mean"),),
                filters=(("method", "prefix", "Raw"),)),
            Col("PCA", values=(Value("mean"),),
                filters=(("method", "role", "pca"),)),
            Col("LDA", values=(Value("mean"),),
                filters=(("method", "prefix", "LDA"),)),
        ],
    },

    # ------------------------------------------------------------------
    # make_extra_tables.stats_strong() on top of ext_stats_strong.main()
    # ------------------------------------------------------------------
    "tab_stats_strong.tex": {
        "csv": ["results_ext/stats_strong.csv"],
        "layout": "stats",                   # cells 0-1 labels, 2-5 values
        "n_labels": 2,
        # stats_strong() keeps a subset of the 14 CSV rows; the printed
        # (dataset label, condition label) identifies the exact CSV keys.
        # "clean" is stored as noise=clean, level 0.0.
        "rows": {
            ("UCI", "gaussian 0.05"): {"dataset": "UCI-8x8", "noise": "gaussian", "level": 0.05},
            ("UCI", "gaussian 0.1"): {"dataset": "UCI-8x8", "noise": "gaussian", "level": 0.1},
            ("UCI", "gaussian 0.2"): {"dataset": "UCI-8x8", "noise": "gaussian", "level": 0.2},
            ("UCI", "gaussian 0.3"): {"dataset": "UCI-8x8", "noise": "gaussian", "level": 0.3},
            ("UCI", "saltpepper 0.2"): {"dataset": "UCI-8x8", "noise": "saltpepper", "level": 0.2},
            ("ORL", "clean"): {"dataset": "ORL-faces", "noise": "clean", "level": 0.0},
            ("ORL", "gaussian 0.1"): {"dataset": "ORL-faces", "noise": "gaussian", "level": 0.1},
            ("ORL", "gaussian 0.2"): {"dataset": "ORL-faces", "noise": "gaussian", "level": 0.2},
            ("ORL", "saltpepper 0.2"): {"dataset": "ORL-faces", "noise": "saltpepper", "level": 0.2},
        },
        "cols": [
            # Delta 2 decimals, CI bounds 2 decimals, Cliff's delta 2 decimals,
            # p_Holm 3 decimals (stats_strong() prints "$<0.001$" below 0.001,
            # handled as an upper bound).
            Col(r"$\Delta$ (pp)", values=(Value("mean_diff_pp", 1.0, 2),)),
            Col(r"95\% CI", values=(Value("ci_lo_pp", 1.0, 2, "ci_lo_pp"),
                                   Value("ci_hi_pp", 1.0, 2, "ci_hi_pp"))),
            Col(r"Cliff's $\delta$", values=(Value("cliffs_delta", 1.0, 2),)),
            Col(r"$p_{\mathrm{Holm}}$", values=(Value("p_holm", 1.0, 3),)),
        ],
    },

    # ------------------------------------------------------------------
    # make_extra_tables.baselines()
    # ------------------------------------------------------------------
    "tab_baselines_extra.tex": {
        "csv": ["results_ext/baselines_extra.csv"],
        "layout": "group_header",            # \multicolumn group line, then rows
        "n_labels": 2,
        # The group is the \multicolumn header (matched by substring); the
        # method is cell 1.  baselines() uses specs {"UCI-8x8": [0.2, 0.3],
        # "MNIST-28x28": [0.3, 0.5], "ORL-faces": [0.2, 0.3]} and the methods
        # ("DAE", "DAE (PCA-100)", "KPCA-RBF (Nyström)", "RDA (CV)",
        #  "RDA (CV, PCA-100)").
        "groups": {
            "UCI": {"dataset": "UCI-8x8",
                    "roles": {"DAE": "DAE", "Kernel PCA": "KPCA-RBF (Nyström)",
                              "RDA": "RDA (CV)"},
                    "conditions": {"Clean": ("clean", 0.0),
                                   "Moderate": ("gaussian", 0.2),
                                   "Strong": ("gaussian", 0.3)}},
            "MNIST": {"dataset": "MNIST-28x28",
                      "roles": {"DAE": "DAE", "Kernel PCA": "KPCA-RBF (Nyström)",
                                "RDA": "RDA (CV)"},
                      "conditions": {"Clean": ("clean", 0.0),
                                     "Moderate": ("gaussian", 0.3),
                                     "Strong": ("gaussian", 0.5)}},
            "ORL": {"dataset": "ORL-faces",
                    "roles": {"DAE": "DAE (PCA-100)",
                              "Kernel PCA": "KPCA-RBF (Nyström)",
                              "RDA": "RDA (CV, PCA-100)"},
                    "conditions": {"Clean": ("clean", 0.0),
                                   "Moderate": ("gaussian", 0.2),
                                   "Strong": ("gaussian", 0.3)}},
        },
        "cols": [
            # ("condition", "cond", name) expands to the group's noise/level pair
            Col("Clean", values=(Value("acc_mean"),),
                filters=(("condition", "cond", "Clean"),)),
            Col("Moderate", values=(Value("acc_mean"),),
                filters=(("condition", "cond", "Moderate"),)),
            Col("Strong", values=(Value("acc_mean"),),
                filters=(("condition", "cond", "Strong"),)),
        ],
    },

    # ------------------------------------------------------------------
    # make_extra_tables.real_degradations()
    # ------------------------------------------------------------------
    "tab_real.tex": {
        "csv": ["results_ext/real_degradations.csv"],
        "layout": "dataset_rows",            # cell 0 = dataset (empty = repeat),
        "n_labels": 2,                       # cell 1 = condition
        # real_degradations() mapping = {"UCI-8x8": [("Raw (64D)", "Raw"),
        #   ("PCA-30", "PCA-30"), ("LDA-9", "LDA-9")],
        #  "ORL-faces": [("Raw", "Raw"), ("PCA-100", "PCA-100"),
        #   ("PCA-100+LDA-39", "LDA-39")]}
        # The printed condition is the CSV condition (unescaped).
        "groups": {
            "UCI": {"dataset": "UCI-8x8",
                    "roles": {"Raw": "Raw (64D)", "PCA": "PCA-30", "LDA": "LDA-9"}},
            "ORL": {"dataset": "ORL-faces",
                    "roles": {"Raw": "Raw", "PCA": "PCA-100",
                              "LDA": "PCA-100+LDA-39"}},
        },
        "cols": [
            Col("Raw", values=(Value("acc_1nn"),), filters=(("method", "role", "Raw"),)),
            Col("PCA", values=(Value("acc_1nn"),), filters=(("method", "role", "PCA"),)),
            Col("LDA", values=(Value("acc_1nn"),), filters=(("method", "role", "LDA"),)),
        ],
    },

    # ------------------------------------------------------------------
    # tab_tuned.tex has no generator (hand-written).  Only the "LDA CV-tuned"
    # column can be traced, to tuned_lda_summary.csv (aggregated from the
    # ext_tuned_lda.py runs); the other columns have no source in that CSV.
    # ------------------------------------------------------------------
    "tab_tuned.tex": {
        "csv": ["results_ext/tuned_lda_summary.csv"],
        "layout": "dataset_condition",       # cell 0 = dataset, cell 1 = condition
        "n_labels": 2,
        "groups": {
            # The CV-tuned LDA of each dataset: LDA-9 for UCI/MNIST, and for
            # ORL the only tuned LDA pipeline that was run, PCA-100+LDA-39.
            # clean_noise: the level-0 rows are repeated under several noise
            # names with identical values (verified at run time); UCI has no
            # "clean" run, so noise=gaussian level=0.0 is pinned explicitly.
            "UCI-8x8": {"dataset": "UCI-8x8",
                        "roles": {"tuned": "LDA-9 (CV-tuned)"},
                        "clean_noise": "gaussian"},
            "MNIST": {"dataset": "MNIST-28x28",
                      "roles": {"tuned": "LDA-9 (CV-tuned)"},
                      "clean_noise": "clean"},
            "ORL": {"dataset": "ORL-faces",
                    "roles": {"tuned": "PCA-100+LDA-39 (CV-tuned)"},
                    "clean_noise": "clean"},
        },
        "conditions": {"Gaussian 0.2": ("gaussian", 0.2),
                       "Gaussian 0.3": ("gaussian", 0.3),
                       "Gaussian 0.5": ("gaussian", 0.5),
                       "S&P 0.2": ("saltpepper", 0.2)},
        "cols": [
            Col("LDA", unverified="tuned_lda_summary.csv stores only CV-tuned "
                                  "methods; the plain LDA accuracy is in no mapped CSV"),
            Col("LDA CV-tuned", values=(Value("mean", 100.0, 2),),
                filters=(("method", "role", "tuned"),)),
            Col("PCA ref.", unverified="tuned_lda_summary.csv has no PCA "
                                       "reference accuracy"),
            Col("gain (pp)", unverified="gain = LDA CV-tuned - LDA; the plain "
                                        "LDA value has no source in the mapped CSV"),
        ],
    },
}

# Tables deliberately outside the automated map (hand-written or generated by
# scripts that are not part of this audit).  They are skipped with a reason.
SKIP_REASONS = {
    name: "hand-written table / not in the automated source map"
    for name in (
        "tab_clean.tex", "tab_gaussian.tex", "tab_orl.tex", "tab_mnist.tex",
        "tab_aug_fixed.tex", "tab_augmentation.tex", "tab_cnn.tex", "tab_cv.tex",
        "tab_decision.tex", "tab_mlp.tex", "tab_ncm.tex", "tab_saltpepper.tex",
        "tab_shrinkage.tex", "tab_stats.tex", "tab_structured.tex",
    )
}


# ===========================================================================
# 3. LaTeX parsing
# ===========================================================================
class MappingError(Exception):
    """The map or the table structure could not be applied."""


_MARKUP_RE = re.compile(
    r"\\(?:textbf|emph|mathrm|text|mathbf|mathit|underline)\{([^{}]*)\}")
_RULE_RE = re.compile(
    r"\\(?:toprule|midrule|bottomrule|cmidrule(?:\([^)]*\))?\{[^}]*\})")
_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def strip_comment(line: str) -> str:
    """Drop a LaTeX comment; an escaped \\% is not a comment."""
    return re.sub(r"(?<!\\)%.*$", "", line)


def label_text(cell: str) -> str:
    """Plain text of a label cell (markup and math delimiters removed)."""
    s = cell
    s = s.replace(r"\_", "_").replace(r"\&", "&").replace(r"\%", "%")
    s = _MARKUP_RE.sub(r"\1", s)
    s = s.replace("$", "")
    s = re.sub(r"\\[A-Za-z]+", " ", s)
    s = s.replace("{", "").replace("}", "")
    return " ".join(s.split())


def numeric_tokens(cell: str):
    """[(text, is_upper_bound)] for every number printed in a value cell."""
    s = cell
    s = s.replace(r"\%", "%").replace(r"\&", "&")
    s = _MARKUP_RE.sub(r"\1", s)
    s = s.replace("$", "").replace("{", "").replace("}", "")
    s = re.sub(r"\\[A-Za-z]+", " ", s)
    out = []
    for m in _NUMBER_RE.finditer(s):
        before = s[:m.start()].rstrip()
        # "$<0.001$" prints an upper bound, not a value
        out.append((m.group(0), before.endswith("<")))
    return out


@dataclass
class TexRow:
    line: int
    cells: list
    section: int


def parse_table(path: Path):
    """Return (header_cells, [TexRow]) for one LaTeX table.

    Comments are stripped, rule commands removed, cells split on unescaped
    '&'; only rows after the first \\midrule are data rows.
    """
    header = None
    rows = []
    in_body = False
    section = 0
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = strip_comment(raw).strip()
        if not line or line.startswith(r"\begin") or line.startswith(r"\end"):
            continue
        had_midrule = r"\midrule" in line
        line = _RULE_RE.sub("", line).strip()
        if had_midrule:
            if in_body:
                section += 1
            in_body = True
            if not line:
                continue
        if not line:
            continue
        if line.endswith(r"\\"):
            line = line[:-2].rstrip()
        if not line:
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)&", line)]
        if not in_body:
            header = header if header is not None else cells
            continue
        rows.append(TexRow(line_no, cells, section))
    if header is None:
        raise MappingError("no header row before the first \\midrule")
    return header, rows


# ===========================================================================
# 4. CSV lookup helpers
# ===========================================================================
_CSV_CACHE = {}


def load_csv(rel: str) -> pd.DataFrame:
    if rel not in _CSV_CACHE:
        path = ROOT / rel
        if not path.exists():
            raise MappingError(f"missing CSV {rel}")
        _CSV_CACHE[rel] = pd.read_csv(path)
    return _CSV_CACHE[rel]


def apply_filters(df: pd.DataFrame, filters) -> pd.DataFrame:
    """Restrict a CSV to the rows matching every (column, op, value) filter."""
    for col, op, arg in filters:
        if col not in df.columns:
            raise MappingError(f"CSV has no column {col!r}")
        if op == "eq":
            df = df[df[col] == arg]
        elif op == "prefix":
            df = df[df[col].astype(str).str.startswith(arg)]
        elif op == "level":
            df = df[df[col].round(2) == round(float(arg), 2)]
        else:
            raise MappingError(f"unknown filter op {op!r}")
    return df


def resolve_filters(filters, ctx) -> list:
    """Expand role/condition references of the column rules with the row context."""
    out = []
    for col, op, arg in filters:
        if op == "role":
            roles = (ctx.get("group") or {}).get("roles", {})
            if arg not in roles:
                raise MappingError(f"role {arg!r} is not defined for {ctx['label']!r}")
            out.append((col, "eq", roles[arg]))
        elif op == "cond":
            conds = (ctx.get("group") or {}).get("conditions", {})
            if arg not in conds:
                raise MappingError(f"condition {arg!r} is not defined for {ctx['label']!r}")
            noise, level = conds[arg]
            out.append(("noise", "eq", noise))
            out.append(("level", "level", level))
        else:
            out.append((col, op, arg))
    return out


def fmt_filters(filters) -> str:
    ops = {"eq": "==", "prefix": "startswith ", "level": "~="}
    return ", ".join(f"{c}{ops.get(op, op)}{a!r}" for c, op, a in filters)


# ===========================================================================
# 5. Row contexts
# ===========================================================================
def row_context(spec: dict, row: TexRow, state: dict):
    """Context of one body row, or None for a \\multicolumn group header."""
    layout = spec["layout"]
    cells = row.cells

    if cells and cells[0].startswith(r"\multicolumn"):
        if layout != "group_header":
            # A group header in another layout would silently drop rows: error.
            raise MappingError(f"line {row.line}: unexpected \\multicolumn row")
        text = label_text(cells[0])
        key = next((k for k in spec["groups"] if k in text), None)
        if key is None:
            raise MappingError(f"line {row.line}: group header {text!r} matches no group")
        state["group"] = spec["groups"][key]
        return None

    if layout == "matrix":
        label = label_text(cells[0])
        if "row_map" in spec:
            entry = spec["row_map"].get(label)
            if entry is None:
                raise MappingError(f"line {row.line}: row label {label!r} is not in row_map")
            filters = [(k, "eq", v) for k, v in entry.items()]
        else:
            filters = [(spec["row_key"], "eq", label)]
        ctx = {"label": label, "csv": spec["csv"][0], "filters": filters, "group": None}
        if label in spec.get("derived_rows", {}):
            ctx["derived"] = spec["derived_rows"][label]
        return ctx

    if layout == "group_rows":
        dataset = label_text(cells[0]) or state.get("dataset")
        if dataset is None:
            raise MappingError(f"line {row.line}: no dataset label")
        state["dataset"] = dataset
        condition = label_text(cells[1])
        group = spec["groups"].get(dataset)
        if group is None:
            raise MappingError(f"line {row.line}: dataset {dataset!r} is not mapped")
        if condition not in spec["conditions"]:
            raise MappingError(f"line {row.line}: condition {condition!r} is not mapped")
        noise, level = spec["conditions"][condition]
        return {"label": f"{dataset} / {condition}", "csv": group["csv"],
                "group": group,
                "filters": [("noise", "eq", noise), ("level", "level", level)]}

    if layout == "group_header":
        group = state.get("group")
        if group is None:
            raise MappingError(f"line {row.line}: method row before any group header")
        method = label_text(cells[1])
        if method not in group["roles"]:
            raise MappingError(f"line {row.line}: method {method!r} is not mapped "
                               f"for {group['dataset']}")
        return {"label": f"{group['dataset']} / {method}", "csv": spec["csv"][0],
                "group": group,
                "filters": [("dataset", "eq", group["dataset"]),
                            ("method", "eq", group["roles"][method])]}

    if layout == "dataset_rows":
        dataset = label_text(cells[0]) or state.get("dataset")
        if dataset is None:
            raise MappingError(f"line {row.line}: no dataset label")
        state["dataset"] = dataset
        group = spec["groups"].get(dataset)
        if group is None:
            raise MappingError(f"line {row.line}: dataset {dataset!r} is not mapped")
        condition = label_text(cells[1])
        return {"label": f"{dataset} / {condition}", "csv": spec["csv"][0],
                "group": group,
                "filters": [("dataset", "eq", group["dataset"]),
                            ("condition", "eq", condition)]}

    if layout == "stats":
        key = (label_text(cells[0]), label_text(cells[1]))
        entry = spec["rows"].get(key)
        if entry is None:
            raise MappingError(f"line {row.line}: row {key!r} is not in the map")
        return {"label": f"{key[0]} / {key[1]}", "csv": spec["csv"][0], "group": None,
                "filters": [("dataset", "eq", entry["dataset"]),
                            ("noise", "eq", entry["noise"]),
                            ("level", "level", entry["level"])]}

    if layout == "dataset_condition":
        dataset = label_text(cells[0])
        condition = label_text(cells[1])
        group = spec["groups"].get(dataset)
        if group is None:
            raise MappingError(f"line {row.line}: dataset {dataset!r} is not mapped")
        base = [("dataset", "eq", group["dataset"])]
        if condition == "Clean":
            # Level-0 rows are repeated under several noise names with the same
            # values; pin one noise explicitly and prove the others agree.
            noise = group["clean_noise"]
            return {"label": f"{dataset} / {condition}", "csv": spec["csv"][0],
                    "group": group,
                    "filters": base + [("noise", "eq", noise), ("level", "level", 0.0)],
                    "verify_level0": True}
        if condition not in spec["conditions"]:
            raise MappingError(f"line {row.line}: condition {condition!r} is not mapped")
        noise, level = spec["conditions"][condition]
        return {"label": f"{dataset} / {condition}", "csv": spec["csv"][0],
                "group": group,
                "filters": base + [("noise", "eq", noise), ("level", "level", level)]}

    raise MappingError(f"unknown layout {layout!r}")


# ===========================================================================
# 6. Checking
# ===========================================================================
def decimals_of(token: str) -> int:
    return len(token.split(".")[1]) if "." in token else 0


def tolerance(token: str) -> float:
    """Half a unit of the last printed digit (plus a tiny float epsilon)."""
    return 0.5 * 10 ** (-decimals_of(token)) + 1e-9


class TableCheck:
    def __init__(self, name: str, spec: dict):
        self.name = name
        self.spec = spec
        self.rows_seen = 0
        self.cells = {"MATCH": 0, "MISMATCH": 0, "DERIVED": 0,
                      "UNVERIFIED": 0, "ERROR": 0}
        self.comparisons = 0
        self.matches = 0
        self.mismatches = []          # dicts: row, col, value, tex, csv, diff
        self.errors = []              # strings
        self.notes = []               # strings
        self.unverified_cells = []    # (row, col, reason)

    def error(self, row: str, col: str, message: str):
        self.cells["ERROR"] += 1
        self.errors.append(f"{row} | {col} | {message}")

    def note(self, message: str):
        if message not in self.notes:
            self.notes.append(message)

    def unverified(self, row: str, col: str, reason: str):
        self.cells["UNVERIFIED"] += 1
        self.unverified_cells.append((row, col, reason))

    def unverified_groups(self):
        groups = {}
        for row, col, reason in self.unverified_cells:
            key = (col, reason)
            count, example = groups.get(key, (0, row))
            groups[key] = (count + 1, example)
        return groups


def compare_token(chk: TableCheck, ctx: dict, col: Col, value: Value,
                  token: str, upper_bound: bool, csv_value: float):
    """Compare one printed number with its CSV value and record the outcome."""
    tex_value = float(token)
    tol = tolerance(token)
    if upper_bound:
        ok = csv_value < tex_value          # "$<0.001$" prints a bound
    else:
        ok = abs(csv_value - tex_value) <= tol
    chk.comparisons += 1
    if ok:
        chk.matches += 1
    else:
        chk.mismatches.append({
            "row": ctx["label"], "col": col.header, "value": value.name,
            "tex": token, "csv": csv_value, "diff": csv_value - tex_value,
        })
    return ok


def evaluate_cell(chk: TableCheck, ctx: dict, col: Col, cell: str):
    if col.unverified:
        chk.unverified(ctx["label"], col.header, col.unverified)
        return
    tokens = numeric_tokens(cell)
    if not tokens:
        chk.unverified(ctx["label"], col.header,
                       "no number printed in the cell ('--' or empty)")
        return
    if len(tokens) != len(col.values):
        chk.error(ctx["label"], col.header,
                  f"{len(tokens)} number(s) printed, the map has "
                  f"{len(col.values)} value rule(s)")
        return

    try:
        col_filters = resolve_filters(col.filters, ctx)
        df = load_csv(ctx["csv"])
    except MappingError as exc:
        chk.error(ctx["label"], col.header, str(exc))
        return

    if ctx.get("derived"):
        # Derived cells ignore the row filter: mnistc() averages the whole
        # method column (all corruptions), not the rows of the Mean line.
        try:
            sub = apply_filters(df, col_filters)
        except MappingError as exc:
            chk.error(ctx["label"], col.header, str(exc))
            return
        if sub.empty:
            chk.error(ctx["label"], col.header, "derived lookup matched 0 CSV rows")
            return
        ok_all = True
        for (token, upper), value in zip(tokens, col.values):
            if value.column not in sub.columns:
                chk.error(ctx["label"], col.header,
                          f"CSV has no column {value.column!r}")
                ok_all = False
                continue
            csv_value = float(sub[value.column].mean()) * value.scale
            ok_all &= compare_token(chk, ctx, col, value, token, upper, csv_value)
        chk.cells["DERIVED" if ok_all else "MISMATCH"] += 1
        return

    filters = ctx["filters"] + col_filters
    try:
        sub = apply_filters(df, filters)
    except MappingError as exc:
        chk.error(ctx["label"], col.header, str(exc))
        return

    if len(sub) != 1:
        chk.error(ctx["label"], col.header,
                  f"lookup matched {len(sub)} CSV rows (need exactly 1): "
                  f"{fmt_filters(filters)}")
        return

    row = sub.iloc[0]
    ok_all = True
    for (token, upper), value in zip(tokens, col.values):
        if value.column not in row.index:
            chk.error(ctx["label"], col.header,
                      f"CSV has no column {value.column!r}")
            ok_all = False
            continue
        raw = row[value.column]
        if pd.isna(raw):
            chk.error(ctx["label"], col.header,
                      f"CSV value {value.column!r} is missing")
            ok_all = False
            continue
        ok_all &= compare_token(chk, ctx, col, value, token, upper,
                                float(raw) * value.scale)
    chk.cells["MATCH" if ok_all else "MISMATCH"] += 1


def verify_level0(chk: TableCheck, ctx: dict):
    """Prove that all level-0 rows of a dataset hold the same values.

    tab_tuned.tex prints one "Clean" row per dataset, but the summary CSV has
    the level-0 result repeated under several noise names (dropout, gaussian,
    saltpepper, uniform).  The explicit row filter pins one of them; this check
    proves the others agree instead of trusting the choice.
    """
    dataset = ctx["group"]["dataset"]
    df = load_csv(ctx["csv"])
    sub = df[(df["dataset"] == dataset) & (df["level"].round(2) == 0.0)]
    if sub.empty:
        chk.error(ctx["label"], "(all)", "no level-0 rows to verify")
        return
    bad = [m for m, g in sub.groupby("method")
           if float(g["mean"].max() - g["mean"].min()) > 1e-9]
    if bad:
        chk.error(ctx["label"], "(all)",
                  f"level-0 rows disagree across noise names for {bad}")
    else:
        chk.note(f"{ctx['label']}: all {len(sub)} level-0 rows agree "
                 f"({', '.join(sorted(sub['method'].unique()))})")


def run_table(name: str, spec: dict) -> TableCheck:
    chk = TableCheck(name, spec)
    for rel in spec["csv"]:
        load_csv(rel)                       # fail once, early, if a source is missing
    header, rows = parse_table(TABLES / name)
    n_labels = spec["n_labels"]
    if len(header) != n_labels + len(spec["cols"]):
        raise MappingError(f"header has {len(header)} cells, the map describes "
                           f"{n_labels + len(spec['cols'])}")
    state = {}
    for row in rows:
        try:
            ctx = row_context(spec, row, state)
        except MappingError as exc:
            chk.error("(row)", "(all)", str(exc))
            continue
        if ctx is None:                     # group header
            continue
        chk.rows_seen += 1
        if len(row.cells) != len(header):
            chk.error(ctx["label"], "(all)",
                      f"line {row.line}: {len(row.cells)} cells, header has "
                      f"{len(header)}")
            continue
        if ctx.get("verify_level0"):
            verify_level0(chk, ctx)
        for j, col in enumerate(spec["cols"]):
            evaluate_cell(chk, ctx, col, row.cells[n_labels + j])
    return chk


# ===========================================================================
# 7. Report
# ===========================================================================
def report_table(chk: TableCheck):
    spec = chk.spec
    src = ", ".join(spec["csv"])
    c = chk.cells
    status = "FAIL" if (c["MISMATCH"] or c["ERROR"]) else "OK"
    print(f"{status}  {chk.name}  <-  {src}  [{spec['layout']}]")
    print(f"      rows {chk.rows_seen}, cells {sum(c.values())} = "
          f"MATCH {c['MATCH']} + MISMATCH {c['MISMATCH']} + DERIVED {c['DERIVED']} + "
          f"UNVERIFIED {c['UNVERIFIED']} + ERROR {c['ERROR']}")
    for note in chk.notes:
        print(f"      note: {note}")
    for m in chk.mismatches:
        print(f"      MISMATCH  {m['row']} | {m['col']} | {m['value']} | "
              f"tex={m['tex']} csv={m['csv']:.6f} diff={m['diff']:+.6f}")
    for e in chk.errors:
        print(f"      ERROR     {e}")
    for (col, reason), (count, example) in chk.unverified_groups().items():
        print(f"      UNVERIFIED {col} ({count} cells, e.g. {example}): {reason}")


def main() -> int:
    print("Numeric consistency check of paper/tables/*.tex against their CSV sources")
    print(f"project root: {ROOT}")
    print("=" * 78)

    checked = skipped = 0
    totals = {"comparisons": 0, "matches": 0, "mismatches": 0,
              "unverified": 0, "derived": 0, "errors": 0}
    all_mismatches = []
    all_errors = []
    failed = False

    for path in sorted(TABLES.glob("*.tex")):
        name = path.name
        if name not in TABLE_MAP:
            reason = SKIP_REASONS.get(name, "not in the automated source map")
            print(f"SKIP  {name}: {reason}")
            skipped += 1
            continue
        spec = TABLE_MAP[name]
        try:
            chk = run_table(name, spec)
        except MappingError as exc:
            print(f"FAIL  {name}: mapping error: {exc}")
            checked += 1
            totals["errors"] += 1
            all_errors.append(f"{name}: {exc}")
            failed = True
            continue
        report_table(chk)
        checked += 1
        totals["comparisons"] += chk.comparisons
        totals["matches"] += chk.matches
        totals["mismatches"] += len(chk.mismatches)
        totals["unverified"] += chk.cells["UNVERIFIED"]
        totals["derived"] += chk.cells["DERIVED"]
        totals["errors"] += chk.cells["ERROR"]
        all_mismatches.extend((name, m) for m in chk.mismatches)
        all_errors.extend(f"{name}: {e}" for e in chk.errors)
        if chk.cells["MISMATCH"] or chk.cells["ERROR"]:
            failed = True

    print("=" * 78)
    print("SUMMARY")
    print(f"  tables checked : {checked}")
    print(f"  tables skipped : {skipped}")
    print(f"  comparisons    : {totals['comparisons']}")
    print(f"  matches        : {totals['matches']}")
    print(f"  mismatches     : {totals['mismatches']}")
    print(f"  unverified     : {totals['unverified']} cells")
    print(f"  derived        : {totals['derived']} cells")
    print(f"  errors         : {totals['errors']}")
    print("  mismatch list  :")
    if all_mismatches:
        for name, m in all_mismatches:
            print(f"    - {name} | {m['row']} | {m['col']} | {m['value']} | "
                  f"tex={m['tex']} csv={m['csv']:.6f} diff={m['diff']:+.6f}")
    else:
        print("    (none)")
    if all_errors:
        print("  error list     :")
        for e in all_errors:
            print(f"    - {e}")
    print(f"exit code: {1 if failed else 0}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
