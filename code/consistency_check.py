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

import math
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
    optional: bool = False   # no number is printed when the CSV value is NaN
                            # (e.g. the std of a level-0 noise row)
    agg: str = ""           # "mean"/"std": reduce the rows matched by the filters
                            # instead of requiring exactly one row
    minus: str = ""         # subtract this CSV column of the same row before
                            # scaling (gain = best - default)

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
    # Optional per-column overrides, used by tables assembled from several
    # CSVs or whose filter depends on the printed condition label:
    source: str = ""          # key into group["sources"] selecting the CSV
    condition_filters: dict = None  # condition label -> filters, or dataset -> filters
    derived: str = ""         # name of a whole-cell derived check


# ===========================================================================
# 2. Explicit table -> CSV -> column map
#
#    Every entry names the generator function it was derived from.  Row rules
#    come from the table structure (label maps below), column rules from the
#    CSV columns the generator prints.
# ===========================================================================
TABLE_MAP = {
    # ------------------------------------------------------------------
    # make_tables.clean_table()
    # ------------------------------------------------------------------
    "tab_clean.tex": {
        "csv": ["results/clean_accuracy.csv"],
        "layout": "matrix",
        "n_labels": 1,                       # cell 0 = method
        # The printed method is the CSV method name (\% is unescaped by
        # label_text); clean_table() drops duplicate method rows.
        "row_key": "method",
        "cols": [
            # f"{int(r['dim'])}"
            Col("Dim.", values=(Value("dim", 1.0, 0),)),
            # f"{r.acc_1nn*100:.2f}" / f"{r.acc_5nn*100:.2f}"
            Col("1-NN", values=(Value("acc_1nn"),)),
            Col("5-NN", values=(Value("acc_5nn"),)),
        ],
    },

    # ------------------------------------------------------------------
    # make_tables.noise_table(noise, name)
    # ------------------------------------------------------------------
    "tab_gaussian.tex": {
        "csv": ["results/noise_accuracy_summary.csv"],
        "layout": "label_rows",
        "label_rules": [("level", "level")],  # level row label "0", "0.05", ...
        "fixed": [("noise", "eq", "gaussian")],
        "cols": [
            # PRIMARY = ["Raw (64D)", "PCA-10", "PCA-30", "PCA-95% (29)",
            #            "LDA-9", "PCA-30+LDA-9"]
            # f"{mu:.1f}" or f"{mu:.1f}$\pm${sd:.1f}" when the std is not NaN
            Col("Raw (64D)",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "Raw (64D)"),)),
            Col("PCA-10",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "PCA-10"),)),
            Col("PCA-30",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "PCA-30"),)),
            Col(r"PCA-95\% (29)",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "PCA-95% (29)"),)),
            Col("LDA-9",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "LDA-9"),)),
            Col("PCA-30+LDA-9",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "PCA-30+LDA-9"),)),
        ],
    },
    "tab_saltpepper.tex": {
        "csv": ["results/noise_accuracy_summary.csv"],
        "layout": "label_rows",
        "label_rules": [("level", "level")],
        "fixed": [("noise", "eq", "saltpepper")],
        "cols": [
            Col("Raw (64D)",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "Raw (64D)"),)),
            Col("PCA-10",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "PCA-10"),)),
            Col("PCA-30",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "PCA-30"),)),
            Col(r"PCA-95\% (29)",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "PCA-95% (29)"),)),
            Col("LDA-9",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "LDA-9"),)),
            Col("PCA-30+LDA-9",
                values=(Value("acc_1nn_mean"), Value("acc_1nn_std", optional=True)),
                filters=(("method", "eq", "PCA-30+LDA-9"),)),
        ],
    },

    # ------------------------------------------------------------------
    # ext_tables.tab_cv()
    # ------------------------------------------------------------------
    "tab_cv.tex": {
        "csv": ["results_ext/cv_accuracy_summary.csv"],
        "layout": "matrix",
        "n_labels": 1,                       # cell 0 = method
        "row_key": "method",
        # levels = [("clean", 0.0), ("gaussian", 0.2), ("gaussian", 0.3),
        #           ("saltpepper", 0.2)]; cells f"{mean*100:.2f}$\pm${std*100:.2f}"
        "cols": [
            Col("Clean", values=(Value("mean"), Value("std")),
                filters=(("noise", "eq", "clean"), ("level", "level", 0.0))),
            Col("Gaussian 0.2", values=(Value("mean"), Value("std")),
                filters=(("noise", "eq", "gaussian"), ("level", "level", 0.2))),
            Col("Gaussian 0.3", values=(Value("mean"), Value("std")),
                filters=(("noise", "eq", "gaussian"), ("level", "level", 0.3))),
            Col("S\\&P 0.2", values=(Value("mean"), Value("std")),
                filters=(("noise", "eq", "saltpepper"), ("level", "level", 0.2))),
        ],
    },

    # ------------------------------------------------------------------
    # ext_tables.tab_orl()
    # ------------------------------------------------------------------
    "tab_orl.tex": {
        "csv": ["results_ext/orl_accuracy_summary.csv"],
        "layout": "matrix",
        "n_labels": 1,                       # cell 0 = method
        "row_key": "method",                 # "PCA-100$+$LDA-39" -> PCA-100+LDA-39
        # levels = [("clean",0.0), ("gaussian",0.1), ("gaussian",0.2),
        #           ("saltpepper",0.1), ("saltpepper",0.2)]; cells f"{mean*100:.1f}"
        "cols": [
            Col("Clean", values=(Value("mean"),),
                filters=(("noise", "eq", "clean"), ("level", "level", 0.0))),
            Col("G 0.10", values=(Value("mean"),),
                filters=(("noise", "eq", "gaussian"), ("level", "level", 0.1))),
            Col("G 0.20", values=(Value("mean"),),
                filters=(("noise", "eq", "gaussian"), ("level", "level", 0.2))),
            Col("S\\&P 0.10", values=(Value("mean"),),
                filters=(("noise", "eq", "saltpepper"), ("level", "level", 0.1))),
            Col("S\\&P 0.20", values=(Value("mean"),),
                filters=(("noise", "eq", "saltpepper"), ("level", "level", 0.2))),
        ],
    },

    # ------------------------------------------------------------------
    # ext_tables.tab_mnist()
    # ------------------------------------------------------------------
    "tab_mnist.tex": {
        "csv": ["results_ext/mnist_accuracy_summary.csv"],
        "layout": "matrix",
        "n_labels": 1,                       # cell 0 = method
        "row_key": "method",
        # levels = [("clean",0.0), ("gaussian",0.3), ("gaussian",0.5),
        #           ("saltpepper",0.2), ("saltpepper",0.3)]; cells f"{mean*100:.2f}"
        "cols": [
            Col("Clean", values=(Value("mean"),),
                filters=(("noise", "eq", "clean"), ("level", "level", 0.0))),
            Col("G 0.3", values=(Value("mean"),),
                filters=(("noise", "eq", "gaussian"), ("level", "level", 0.3))),
            Col("G 0.5", values=(Value("mean"),),
                filters=(("noise", "eq", "gaussian"), ("level", "level", 0.5))),
            Col("S\\&P 0.2", values=(Value("mean"),),
                filters=(("noise", "eq", "saltpepper"), ("level", "level", 0.2))),
            Col("S\\&P 0.3", values=(Value("mean"),),
                filters=(("noise", "eq", "saltpepper"), ("level", "level", 0.3))),
        ],
    },

    # ------------------------------------------------------------------
    # ext_tables.tab_shrinkage() -- writes tab_shrinkage.tex and, from the
    # same per-row frame, results_ext/shrinkage_best.csv (dataset, noise,
    # level, best_reg, best, default).  The tex prints default*100, best_reg,
    # best*100 and (best-default)*100; the gain is a derived value.
    # ------------------------------------------------------------------
    "tab_shrinkage.tex": {
        "csv": ["results_ext/shrinkage_best.csv"],
        "layout": "dataset_condition",       # cell 0 = dataset, cell 1 = condition
        "n_labels": 2,
        "groups": {
            "ORL-faces": {"dataset": "ORL-faces"},
            "UCI-8x8": {"dataset": "UCI-8x8"},
        },
        "conditions": {"clean": ("clean", 0.0),
                       "gaussian 0.2": ("gaussian", 0.2),
                       "gaussian 0.3": ("gaussian", 0.3),
                       "saltpepper 0.2": ("saltpepper", 0.2)},
        "cols": [
            Col(r"$\epsilon=10^{-3}$", values=(Value("default", 100.0, 2),)),
            Col(r"best $\epsilon$", values=(Value("best_reg", 1.0, 0),)),
            Col("best acc.", values=(Value("best", 100.0, 2),)),
            Col("gain (pp)", values=(Value("best", 100.0, 1, minus="default"),)),
        ],
    },

    # ------------------------------------------------------------------
    # ext_tables.tab_aug_fixed()
    # ------------------------------------------------------------------
    "tab_aug_fixed.tex": {
        "csv": ["results_ext/augmentation_fixed.csv"],
        "layout": "label_rows",
        # The header is a \multicolumn block (4 cells), the data rows have 6;
        # the first column is sigma_train, printed with %g.
        "header_check": False,
        "label_rules": [("sigma_train", "level")],
        "cols": [
            # for st in [0.0, 0.1, 0.2]: d = df[df.sigma_train == st].set_index("sigma_test")
            Col("Test 0.1 PCA", values=(Value("pca30_mean"),),
                filters=(("sigma_test", "level", 0.1),)),
            Col("Test 0.1 LDA", values=(Value("lda9_mean"),),
                filters=(("sigma_test", "level", 0.1),)),
            Col("Test 0.2 PCA", values=(Value("pca30_mean"),),
                filters=(("sigma_test", "level", 0.2),)),
            Col("Test 0.2 LDA", values=(Value("lda9_mean"),),
                filters=(("sigma_test", "level", 0.2),)),
            # f"... / ..."
            Col("Test 0.3 PCA / LDA",
                values=(Value("pca30_mean"), Value("lda9_mean")),
                filters=(("sigma_test", "level", 0.3),)),
        ],
    },

    # ------------------------------------------------------------------
    # ext_tables.tab_mlp()
    # ------------------------------------------------------------------
    "tab_mlp.tex": {
        "csv": ["results_ext/mlp_baseline.csv"],
        "layout": "label_rows",
        # The header line ends with "& \\" (5 cells), the data rows have 4.
        "header_check": False,
        # agg = df.groupby(["dataset","noise","level","train_noise"])
        #           .acc_1nn.agg(["mean","std"]); every key is printed.
        "label_rules": [("dataset", "eq"),
                        ("noise+level", "split"),
                        ("train_noise", "level")],
        "cols": [
            Col("MLP acc. (\\%)",
                values=(Value("acc_1nn", agg="mean"),
                        Value("acc_1nn", agg="std", label="std"))),
        ],
    },

    # ------------------------------------------------------------------
    # tab_ncm.tex (hand-written layout) on top of ext_revisions.py, which
    # stores classifier_revision.csv: 10 repeats per (noise, level, method),
    # one row for level 0.  Printed values are the group means.
    # ------------------------------------------------------------------
    "tab_ncm.tex": {
        "csv": ["results_ext/classifier_revision.csv"],
        "layout": "label_rows",
        # The header is a two-line \multicolumn block (4 cells), data rows 11.
        "header_check": False,
        "label_rules": [("level", "level")],
        # \multicolumn section line -> noise.  Level-0 rows are repeated under
        # four noise names with identical values (verified at run time); the
        # Clean section pins gaussian.
        "sections": {
            "Clean": {"noise": "gaussian", "level~": 0.0, "verify_level0": True},
            "Gaussian": {"noise": "gaussian"},
            "Salt-and-pepper": {"noise": "saltpepper"},
            "Uniform": {"noise": "uniform"},
            "Dropout": {"noise": "dropout"},
        },
        "cols": [
            # 1-NN block: methods Raw (64D), PCA-30, LDA-9, PCA-30+LDA-9
            Col("1-NN Raw", values=(Value("acc_1nn", agg="mean"),),
                filters=(("method", "eq", "Raw (64D)"),)),
            Col("1-NN PCA-30", values=(Value("acc_1nn", agg="mean"),),
                filters=(("method", "eq", "PCA-30"),)),
            Col("1-NN LDA-9", values=(Value("acc_1nn", agg="mean"),),
                filters=(("method", "eq", "LDA-9"),)),
            Col("1-NN P+L", values=(Value("acc_1nn", agg="mean"),),
                filters=(("method", "eq", "PCA-30+LDA-9"),)),
            # NCM block
            Col("NCM Raw", values=(Value("acc_ncm", agg="mean"),),
                filters=(("method", "eq", "Raw (64D)"),)),
            Col("NCM PCA-30", values=(Value("acc_ncm", agg="mean"),),
                filters=(("method", "eq", "PCA-30"),)),
            Col("NCM LDA-9", values=(Value("acc_ncm", agg="mean"),),
                filters=(("method", "eq", "LDA-9"),)),
            Col("NCM P+L", values=(Value("acc_ncm", agg="mean"),),
                filters=(("method", "eq", "PCA-30+LDA-9"),)),
            # Whitened 1-NN block: only LDA-9 and P+L are printed
            Col("Wh. 1-NN LDA-9", values=(Value("acc_whitened_1nn", agg="mean"),),
                filters=(("method", "eq", "LDA-9"),)),
            Col("Wh. 1-NN P+L", values=(Value("acc_whitened_1nn", agg="mean"),),
                filters=(("method", "eq", "PCA-30+LDA-9"),)),
        ],
    },

    # ------------------------------------------------------------------
    # ext_stats.main()
    # ------------------------------------------------------------------
    "tab_stats.tex": {
        "csv": ["results_ext/stats_tests.csv"],
        "layout": "label_rows",
        "label_rules": [("noise", "eq"), ("level", "level")],
        # main = out[(out.method_a == "PCA-30") & (out.method_b == "LDA-9")]
        "fixed": [("method_a", "eq", "PCA-30"), ("method_b", "eq", "LDA-9")],
        "cols": [
            # f"{r.mean_diff_pp:+.1f}"
            Col(r"$\Delta$ acc. (pp)", values=(Value("mean_diff_pp", 1.0, 1),)),
            # "$<$0.001" below 0.001 (an upper bound), else f"{r.p_holm:.3f}"
            Col(r"$p_{\mathrm{Holm}}$", values=(Value("p_holm", 1.0, 3),)),
        ],
    },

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
                "results_ext/svhn_summary.csv",
                "results_ext/ubiris_summary.csv"],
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
            "UBIRIS": {"csv": "results_ext/ubiris_summary.csv",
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
    # make_extra_tables.noisy_eps() on top of ext_noisy_eps.py
    # ------------------------------------------------------------------
    "tab_noisy_eps.tex": {
        "csv": ["results_ext/noisy_eps.csv"],
        "layout": "label_rows",
        # cell 0 = dataset, cell 1 = sigma (printed with %g)
        "label_rules": [("dataset", "eq"), ("sigma", "level")],
        "cols": [
            Col(r"$\epsilon_{\mathrm{clean}}$", values=(Value("eps_clean", 1.0, 0),)),
            Col(r"$\epsilon_{\mathrm{noisy}}$", values=(Value("eps_noisy", 1.0, 0),)),
            Col(r"$\epsilon_{\mathrm{oracle}}$", values=(Value("eps_oracle", 1.0, 0),)),
            Col("acc. clean", values=(Value("acc_clean"),)),
            Col("acc. noisy", values=(Value("acc_noisy"),)),
            Col("acc. oracle", values=(Value("acc_oracle"),)),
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
            # The only tuned scan (tuned_lda.csv) and its summary store just
            # the CV-tuned methods: no CSV holds the plain-LDA column.
            Col("LDA", unverified="no plain-LDA scan exists: tuned_lda.csv and "
                                  "tuned_lda_summary.csv store only CV-tuned methods"),
            Col("LDA CV-tuned", values=(Value("mean", 100.0, 2),),
                filters=(("method", "role", "tuned"),)),
            Col("PCA ref.", unverified="no CSV stores a PCA reference column "
                                       "for the tuned table"),
            Col("gain (pp)", unverified="gain = LDA CV-tuned - LDA; the plain "
                                        "LDA value has no source CSV"),
        ],
    },

    # ------------------------------------------------------------------
    # ext_structured_noise.main(): results_ext/structured_corruption_summary.csv
    # stores mean/std of acc_1nn for each (corruption, level, method).  The
    # tex prints mean*100 at two decimals and repeats the corruption label
    # on the first row of each block only (the blank cells carry it).
    # ------------------------------------------------------------------
    "tab_structured.tex": {
        "csv": ["results_ext/structured_corruption_summary.csv"],
        "layout": "label_rows",
        "label_rules": [("corruption", "carry_map"), ("level", "level")],
        # Keys are the label_text() of the tex cells; CSV names are the keys
        # of CONDITIONS in ext_structured_noise.py.
        "label_maps": {"corruption": {
            "Blur _b": "blur",
            "Occlusion b": "occlusion",
            "Poisson scale": "poisson",
        }},
        "cols": [
            Col("Raw", values=(Value("mean", 100.0, 2),),
                filters=(("method", "eq", "Raw (64D)"),)),
            Col("PCA-30", values=(Value("mean", 100.0, 2),),
                filters=(("method", "eq", "PCA-30"),)),
            Col("LDA-9", values=(Value("mean", 100.0, 2),),
                filters=(("method", "eq", "LDA-9"),)),
            Col("PCA-30+LDA-9", values=(Value("mean", 100.0, 2),),
                filters=(("method", "eq", "PCA-30+LDA-9"),)),
        ],
    },

    # ------------------------------------------------------------------
    # tab_decision.tex has no table generator in code/: its kappa columns
    # are the kappa_eff column of decision_rule_stats.csv (one row per
    # dataset/method), the two crossover columns are recomputed with the
    # formulas in ext_decision_rule.py and ext_decision_link.py, and the
    # Observed text is checked against the observed winners in
    # decision_link.csv (or the high-noise observations it carries).
    # ------------------------------------------------------------------
    "tab_decision.tex": {
        "csv": ["results_ext/decision_rule_stats.csv",
                "results_ext/decision_rule_predictions.csv",
                "results_ext/decision_link.csv"],
        "layout": "matrix",
        "n_labels": 1,                       # cell 0 = dataset
        "header_check": False,               # \multicolumn{2} header has 5 cells
        "groups": {
            "UCI-8x8": {"dataset": "UCI-8x8",
                        "filters": [("dataset", "eq", "UCI-8x8")],
                        "roles": {"pca": "PCA-30", "lda": "LDA-9 (tuned)"}},
            "MNIST-28x28": {"dataset": "MNIST-28x28",
                            "filters": [("dataset", "eq", "MNIST-28x28")],
                            "roles": {"pca": "PCA-100",
                                      "lda": "LDA-9 (tuned)"}},
            "ORL-faces": {"dataset": "ORL-faces",
                          "filters": [("dataset", "eq", "ORL-faces")],
                          "roles": {"pca": "PCA-100",
                                    "lda": "PCA-100+LDA-39 (tuned)"}},
        },
        "cols": [
            Col(r"$\kappa_{\mathrm{PCA}}$",
                values=(Value("kappa_eff", 1.0, 1),),
                filters=(("method", "role", "pca"),)),
            Col(r"$\kappa_{\mathrm{LDA}}$",
                values=(Value("kappa_eff", 1.0, 1),),
                filters=(("method", "role", "lda"),)),
            Col("Predicted crossover (linear)", derived="decision_crossing_linear"),
            Col("Predicted crossover (probit)", derived="decision_crossing_probit"),
            Col("Observed", derived="decision_observed"),
        ],
    },

    # ------------------------------------------------------------------
    # ext_cnn.main(): results_ext/cnn_baseline.csv stores one acc per
    # (dataset, seed, noise, level, train_noise); the CNN column is the
    # mean over seeds.  The PCA reference column is the observed PCA
    # baseline: PCA-30 in results/noise_accuracy_summary.csv for UCI and
    # PCA-100 in results_ext/mnist_accuracy_summary.csv for MNIST.  The two
    # source CSVs do not share noise column names at level 0 (UCI stores
    # the clean row under gaussian, MNIST under clean), so each source has
    # its explicit filter set per printed condition.
    # ------------------------------------------------------------------
    "tab_cnn.tex": {
        "csv": ["results_ext/cnn_baseline.csv",
                "results/noise_accuracy_summary.csv",
                "results_ext/mnist_accuracy_summary.csv"],
        "layout": "dataset_rows",
        "n_labels": 2,
        "apply_dataset_filter": False,       # each column carries its own
        "conditions": {
            "Clean": (),
            "Gaussian 0.2": (),
            "Gaussian 0.3": (),
            "Gaussian 0.3 (noise-augmented)": (),
            "Gaussian 0.5": (),
            "S&P 0.2": (),
        },
        "groups": {
            "UCI": {"dataset": "UCI-8x8",
                    "roles": {"ref": "PCA-30", "dataset": "UCI-8x8"},
                    "sources": {"cnn": "results_ext/cnn_baseline.csv",
                                "pca": "results/noise_accuracy_summary.csv"},
                    "columns": {"cnn": "acc", "pca": "acc_1nn_mean"}},
            "MNIST": {"dataset": "MNIST-28x28",
                      "roles": {"ref": "PCA-100", "dataset": "MNIST-28x28"},
                      "sources": {"cnn": "results_ext/cnn_baseline.csv",
                                  "pca": "results_ext/mnist_accuracy_summary.csv"},
                      "columns": {"cnn": "acc", "pca": "mean"}},
        },
        "cols": [
            Col("CNN", source="cnn",
                values=(Value("cnn", 100.0, 2, agg="mean"),),
                condition_filters={
                    "Clean": (("dataset", "role", "dataset"),
                              ("noise", "eq", "clean"), ("level", "level", 0.0),
                              ("train_noise", "level", 0.0)),
                    "Gaussian 0.2": (("dataset", "role", "dataset"),
                                     ("noise", "eq", "gaussian"), ("level", "level", 0.2),
                                     ("train_noise", "level", 0.0)),
                    "Gaussian 0.3": (("dataset", "role", "dataset"),
                                     ("noise", "eq", "gaussian"), ("level", "level", 0.3),
                                     ("train_noise", "level", 0.0)),
                    "Gaussian 0.3 (noise-augmented)": (
                        ("dataset", "role", "dataset"),
                        ("noise", "eq", "gaussian"), ("level", "level", 0.3),
                        ("train_noise", "level", 0.2)),
                    "Gaussian 0.5": (("dataset", "role", "dataset"),
                                     ("noise", "eq", "gaussian"), ("level", "level", 0.5),
                                     ("train_noise", "level", 0.0)),
                    "S&P 0.2": (("dataset", "role", "dataset"),
                                ("noise", "eq", "saltpepper"), ("level", "level", 0.2),
                                ("train_noise", "level", 0.0)),
                }),
            Col("PCA ref.", source="pca",
                values=(Value("pca", 100.0, 2),),
                filters=(("method", "role", "ref"),),
                condition_filters={
                    "Clean": {
                        "UCI-8x8": (("noise", "eq", "gaussian"), ("level", "level", 0.0)),
                        "MNIST-28x28": (("noise", "eq", "clean"), ("level", "level", 0.0)),
                    },
                    "Gaussian 0.2": (("noise", "eq", "gaussian"), ("level", "level", 0.2)),
                    "Gaussian 0.3": (("noise", "eq", "gaussian"), ("level", "level", 0.3)),
                    "Gaussian 0.3 (noise-augmented)": (
                        ("noise", "eq", "gaussian"), ("level", "level", 0.3)),
                    "Gaussian 0.5": (("noise", "eq", "gaussian"), ("level", "level", 0.5)),
                    "S&P 0.2": (("noise", "eq", "saltpepper"), ("level", "level", 0.2)),
                }),
        ],
    },
}

# Tables deliberately outside the automated map.  They are skipped with a
# reason: a skipped table is NOT a success and is never counted as checked.
SKIP_REASONS = {
    "tab_augmentation.tex":
        "generated by make_tables.augmentation_table() but deliberately "
        "outside the audited map",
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


def multicolumn_text(cell: str) -> str:
    """Plain text of the content of a \\multicolumn{n}{spec}{...} cell."""
    m = re.match(r"\\multicolumn\{[^}]*\}\{[^}]*\}", cell)
    return label_text(cell[m.end():] if m else cell)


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


def resolve_col_filters(col: Col, ctx: dict) -> list:
    """Column filters plus any filters selected by the printed condition."""
    filters = list(col.filters)
    if col.condition_filters is not None:
        cond = ctx.get("condition")
        if cond not in col.condition_filters:
            raise MappingError(f"condition {cond!r} has no filters for {col.header!r}")
        entry = col.condition_filters[cond]
        if isinstance(entry, dict):
            dataset = (ctx.get("group") or {}).get("dataset")
            if dataset not in entry:
                raise MappingError(f"condition {cond!r} has no filters for {dataset!r}")
            entry = entry[dataset]
        filters += list(entry)
    return resolve_filters(filters, ctx)


def resolve_csv_source(col: Col, ctx: dict) -> str:
    """CSV path for a column, allowing a per-column source override."""
    if not col.source:
        return ctx["csv"]
    sources = (ctx.get("group") or {}).get("sources", {})
    if col.source not in sources:
        raise MappingError(f"no CSV source {col.source!r} for {ctx['label']!r}")
    return sources[col.source]


def resolve_column(ctx: dict, name: str) -> str:
    """Resolve a column alias declared by the row's group (e.g. CNN vs MNIST)."""
    mapping = (ctx.get("group") or {}).get("columns", {})
    return mapping.get(name, name)


def _decision_roles(ctx: dict):
    group = ctx.get("group") or {}
    roles = group.get("roles", {})
    dataset = group.get("dataset")
    if dataset is None or "pca" not in roles or "lda" not in roles:
        raise MappingError(f"decision roles pca/lda missing for {ctx['label']!r}")
    return dataset, roles["pca"], roles["lda"]


def _decision_clean_anchor(dataset: str, method: str) -> float:
    pred = load_csv("results_ext/decision_rule_predictions.csv")
    rows = apply_filters(pred, [("dataset", "eq", dataset),
                                ("method", "eq", method)])
    if rows.empty:
        raise MappingError(f"no decision prediction row for {dataset}/{method}")
    anchors = rows["pred_acc"] / rows["pred_ret"]
    if float(anchors.max() - anchors.min()) > 1e-9:
        raise MappingError(f"clean anchor not constant for {dataset}/{method}")
    return float(anchors.iloc[0])


def _decision_kappa(dataset: str, method: str) -> float:
    stats = load_csv("results_ext/decision_rule_stats.csv")
    rows = apply_filters(stats, [("dataset", "eq", dataset),
                                 ("method", "eq", method)])
    if len(rows) != 1:
        raise MappingError(f"expected one kappa row for {dataset}/{method}, "
                           f"matched {len(rows)}")
    return float(rows.iloc[0]["kappa_eff"])


def derived_decision_crossing_linear(ctx: dict):
    """Crossover from ext_decision_rule.main(): sqrt((a_L-a_P)/(a_P k_L-a_L k_P))."""
    dataset, pca, lda = _decision_roles(ctx)
    a_p = _decision_clean_anchor(dataset, pca)
    a_l = _decision_clean_anchor(dataset, lda)
    k_p = _decision_kappa(dataset, pca)
    k_l = _decision_kappa(dataset, lda)
    num = a_l - a_p
    den = a_p * k_l - a_l * k_p
    ratio = num / den if den else -1.0
    return None if ratio <= 0 else math.sqrt(ratio)


def _decision_link_rows(ctx: dict, value_col: str):
    dataset, pca, lda = _decision_roles(ctx)
    link = load_csv("results_ext/decision_link.csv")
    rows = apply_filters(link, [("dataset", "eq", dataset)])
    by_sigma = {}
    for _, r in rows.iterrows():
        by_sigma.setdefault(float(r["sigma"]), {})[r["method"]] = float(r[value_col])
    if not by_sigma:
        raise MappingError(f"no decision_link rows for {dataset}")
    for sigma, methods in by_sigma.items():
        if pca not in methods or lda not in methods:
            raise MappingError(f"decision_link is missing {dataset}/{pca} or "
                               f"{dataset}/{lda} at sigma={sigma}")
    return pca, lda, by_sigma


def derived_decision_crossing_probit(ctx: dict):
    """First sign change of the probit predictions (decision_link.csv).

    Sigma=0 is anchored at a0 from decision_rule_predictions.csv; between
    saved sigma rows the crossing is linearly interpolated.
    """
    pca, lda, by_sigma = _decision_link_rows(ctx, "pred_probit")
    dataset, _, _ = _decision_roles(ctx)
    points = [(0.0, _decision_clean_anchor(dataset, lda)
                    - _decision_clean_anchor(dataset, pca))]
    for sigma in sorted(by_sigma):
        points.append((sigma, by_sigma[sigma][lda] - by_sigma[sigma][pca]))
    roots = []
    for (s0, d0), (s1, d1) in zip(points, points[1:]):
        if d0 == 0.0:
            roots.append(s0)
        elif d0 * d1 < 0.0:
            roots.append(s0 + (s1 - s0) * (0.0 - d0) / (d1 - d0))
        elif d1 == 0.0:
            roots.append(s1)
    positive = [r for r in roots if r > 0.0]
    return min(positive) if positive else None


def derived_decision_observed(ctx: dict):
    """Observed LDA-vs-PCA ordering over the saved decision_link sigmas."""
    pca, lda, by_sigma = _decision_link_rows(ctx, "obs_acc")
    sigmas = sorted(by_sigma)
    diffs = [by_sigma[s][lda] - by_sigma[s][pca] for s in sigmas]
    if all(d > 0 for d in diffs):
        return "lda_all", sigmas[-1]
    if all(d < 0 for d in diffs):
        return "pca_all", None
    return "mixed", None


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
        if layout == "group_header":
            text = multicolumn_text(cells[0])
            key = next((k for k in spec["groups"] if k in text), None)
            if key is None:
                raise MappingError(f"line {row.line}: group header {text!r} matches no group")
            state["group"] = spec["groups"][key]
            return None
        if layout != "label_rows" or "sections" not in spec:
            # A group header in another layout would silently drop rows: error.
            raise MappingError(f"line {row.line}: unexpected \\multicolumn row")

    if layout == "matrix":
        label = label_text(cells[0])
        if "groups" in spec:
            group = spec["groups"].get(label)
            if group is None:
                raise MappingError(f"line {row.line}: row label {label!r} is not in groups")
            ctx = {"label": label, "csv": group.get("csv", spec["csv"][0]),
                   "filters": list(group.get("filters", ())), "group": group}
        elif "row_map" in spec:
            entry = spec["row_map"].get(label)
            if entry is None:
                raise MappingError(f"line {row.line}: row label {label!r} is not in row_map")
            filters = [(k, "eq", v) for k, v in entry.items()]
            ctx = {"label": label, "csv": spec["csv"][0], "filters": filters, "group": None}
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
        base = [] if not spec.get("apply_dataset_filter", True) else [
            ("dataset", "eq", group["dataset"])]
        if "conditions" in spec:
            if condition not in spec["conditions"]:
                raise MappingError(f"line {row.line}: condition {condition!r} is not mapped")
            cond_filters = list(spec["conditions"][condition])
        else:
            cond_filters = [("condition", "eq", condition)]
        return {"label": f"{dataset} / {condition}",
                "csv": group.get("csv", spec["csv"][0]),
                "group": group, "condition": condition,
                "filters": base + cond_filters}

    if layout == "stats":
        key = (label_text(cells[0]), label_text(cells[1]))
        entry = spec["rows"].get(key)
        if entry is None:
            raise MappingError(f"line {row.line}: row {key!r} is not in the map")
        return {"label": f"{key[0]} / {key[1]}", "csv": spec["csv"][0], "group": None,
                "filters": [("dataset", "eq", entry["dataset"]),
                            ("noise", "eq", entry["noise"]),
                            ("level", "level", entry["level"])]}

    if layout == "label_rows":
        # Generic multi-label layout: every label cell is turned into CSV
        # filters by an explicit rule, and a \multicolumn line (if the table
        # has sections) selects the section filters.
        if cells and cells[0].startswith(r"\multicolumn"):
            if "sections" not in spec:
                raise MappingError(f"line {row.line}: unexpected \\multicolumn row")
            text = multicolumn_text(cells[0])
            key = next((k for k in spec["sections"] if k == text), None)
            if key is None:
                raise MappingError(f"line {row.line}: section {text!r} matches no section")
            state["section"] = spec["sections"][key]
            return None
        filters = []
        for i, (colname, kind) in enumerate(spec["label_rules"]):
            text = label_text(cells[i])
            if kind == "carry_map":
                if text:
                    mapping = spec.get("label_maps", {}).get(colname, {})
                    if text not in mapping:
                        raise MappingError(f"line {row.line}: label {text!r} is not "
                                           f"mapped for {colname}")
                    value = mapping[text]
                    state.setdefault("label_carry", {})[colname] = value
                else:
                    value = state.get("label_carry", {}).get(colname)
                    if value is None:
                        raise MappingError(f"line {row.line}: empty {colname} label "
                                           f"with no preceding value")
                filters.append((colname, "eq", value))
            elif kind == "eq":              # label text == CSV value
                filters.append((colname, "eq", text))
            elif kind == "level":           # label text is a number
                try:
                    level = float(text)
                except ValueError:
                    raise MappingError(f"line {row.line}: {text!r} is not a number")
                filters.append((colname, "level", level))
            elif kind == "split":           # "gaussian 0.2" -> noise + level
                parts = text.rsplit(" ", 1)
                try:
                    level = float(parts[-1])
                except (ValueError, IndexError):
                    raise MappingError(f"line {row.line}: cannot split {text!r} "
                                       f"into noise and level")
                filters.append(("noise", "eq", " ".join(parts[:-1])))
                filters.append(("level", "level", level))
            else:
                raise MappingError(f"unknown label rule {kind!r}")
        section = state.get("section") or {}
        for k, v in section.items():
            if k == "verify_level0":
                continue
            # "level~" uses the rounded level comparison, plain keys use ==
            if k.endswith("~"):
                filters.append((k[:-1], "level", v))
            else:
                filters.append((k, "eq", v))
        filters += list(spec.get("fixed", ()))
        label = " / ".join(label_text(c) for c in cells[:len(spec["label_rules"])])
        ctx = {"label": label, "csv": spec["csv"][0], "group": None,
               "filters": filters}
        if section.get("verify_level0"):
            ctx["verify_level0_section"] = True
        return ctx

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


def _record_derived_mismatch(chk: TableCheck, ctx: dict, col: Col,
                             tex: str, csv_value: float, diff: float):
    chk.cells["MISMATCH"] += 1
    chk.mismatches.append({
        "row": ctx["label"], "col": col.header, "value": col.derived,
        "tex": tex, "csv": csv_value, "diff": diff,
    })


def evaluate_derived_cell(chk: TableCheck, ctx: dict, col: Col, cell: str):
    """Check a computed cell with an explicit formula from the generator."""
    try:
        if col.derived == "decision_crossing_linear":
            expected = derived_decision_crossing_linear(ctx)
        elif col.derived == "decision_crossing_probit":
            expected = derived_decision_crossing_probit(ctx)
        elif col.derived == "decision_observed":
            kind, max_sigma = derived_decision_observed(ctx)
            text = label_text(cell).strip().lower()
            tokens = numeric_tokens(cell)
            if kind == "pca_all":
                ok = (not tokens) and text == "pca at every level"
            elif kind == "lda_all":
                ok = ("lda ahead" in text and len(tokens) == 1
                      and abs(float(tokens[0][0]) - max_sigma) <= 1e-9)
            else:
                ok = False
            if ok:
                chk.cells["DERIVED"] += 1
            else:
                _record_derived_mismatch(
                    chk, ctx, col, label_text(cell),
                    max_sigma if max_sigma is not None else float("nan"), 0.0)
            return
        else:
            raise MappingError(f"unknown derived check {col.derived!r}")
    except MappingError as exc:
        chk.error(ctx["label"], col.header, str(exc))
        return

    tokens = numeric_tokens(cell)
    if expected is None:
        if not tokens and label_text(cell).strip().lower() == "none":
            chk.cells["DERIVED"] += 1
        else:
            _record_derived_mismatch(
                chk, ctx, col, tokens[0][0] if tokens else label_text(cell),
                float("nan"), 0.0)
        return
    if len(tokens) != 1:
        _record_derived_mismatch(
            chk, ctx, col, tokens[0][0] if tokens else label_text(cell),
            expected, expected)
        return
    token, upper = tokens[0]
    ok = compare_token(chk, ctx, col, Value(col.derived), token, upper, expected)
    chk.cells["DERIVED" if ok else "MISMATCH"] += 1


def evaluate_cell(chk: TableCheck, ctx: dict, col: Col, cell: str):
    if col.unverified:
        chk.unverified(ctx["label"], col.header, col.unverified)
        return
    if col.derived:
        evaluate_derived_cell(chk, ctx, col, cell)
        return
    tokens = numeric_tokens(cell)
    if not tokens:
        chk.unverified(ctx["label"], col.header,
                       "no number printed in the cell ('--' or empty)")
        return
    try:
        col_filters = resolve_col_filters(col, ctx)
        df = load_csv(resolve_csv_source(col, ctx))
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
            column = resolve_column(ctx, value.column)
            if column not in sub.columns:
                chk.error(ctx["label"], col.header,
                          f"CSV has no column {column!r}")
                ok_all = False
                continue
            csv_value = float(sub[column].mean()) * value.scale
            ok_all &= compare_token(chk, ctx, col, value, token, upper, csv_value)
        chk.cells["DERIVED" if ok_all else "MISMATCH"] += 1
        return

    filters = ctx["filters"] + col_filters
    try:
        sub = apply_filters(df, filters)
    except MappingError as exc:
        chk.error(ctx["label"], col.header, str(exc))
        return

    if sub.empty:
        chk.error(ctx["label"], col.header,
                  f"lookup matched 0 CSV rows: {fmt_filters(filters)}")
        return
    if len(sub) != 1 and not all(v.agg for v in col.values):
        chk.error(ctx["label"], col.header,
                  f"lookup matched {len(sub)} CSV rows (need exactly 1): "
                  f"{fmt_filters(filters)}")
        return

    # Pair printed numbers with value rules; an optional rule may have no
    # printed number when its CSV value is NaN (std of a level-0 row).
    pairs = []
    ti = 0
    for value in col.values:
        if ti < len(tokens):
            token, upper = tokens[ti]
            pairs.append((token, upper, value))
            ti += 1
        elif value.optional:
            pairs.append((None, False, value))
        else:
            chk.error(ctx["label"], col.header,
                      f"{len(tokens)} number(s) printed, the map has "
                      f"{len(col.values)} value rule(s)")
            return
    if ti != len(tokens):
        chk.error(ctx["label"], col.header,
                  f"{len(tokens)} number(s) printed, the map has "
                  f"{len(col.values)} value rule(s)")
        return

    ok_all = True
    for token, upper, value in pairs:
        column = resolve_column(ctx, value.column)
        if column not in sub.columns:
            chk.error(ctx["label"], col.header,
                      f"CSV has no column {column!r}")
            ok_all = False
            continue
        minus_column = resolve_column(ctx, value.minus) if value.minus else ""
        if minus_column and minus_column not in sub.columns:
            chk.error(ctx["label"], col.header,
                      f"CSV has no column {minus_column!r}")
            ok_all = False
            continue
        if value.agg == "mean":
            raw = sub[column].mean()
        elif value.agg == "std":
            raw = sub[column].std()
        elif value.agg:
            chk.error(ctx["label"], col.header,
                      f"unknown aggregation {value.agg!r}")
            ok_all = False
            continue
        else:
            raw = sub.iloc[0][column]
        if value.minus:
            raw = raw - sub.iloc[0][minus_column]
        if token is None:
            # optional number not printed: the CSV value must be NaN
            if pd.notna(raw):
                chk.error(ctx["label"], col.header,
                          f"CSV value {value.column!r} exists but the table "
                          f"prints no number")
                ok_all = False
            continue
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


def verify_level0_section(chk: TableCheck, ctx: dict, spec: dict):
    """Prove that the level-0 rows agree across every noise name.

    classifier_revision.csv repeats the clean result under four noise names
    (gaussian, saltpepper, uniform, dropout) and the Clean section of
    tab_ncm.tex pins one of them.  This check proves the others agree for
    every method and every CSV column the table prints.
    """
    df = load_csv(ctx["csv"])
    sub = df[df["level"].round(2) == 0.0]
    if sub.empty:
        chk.error(ctx["label"], "(all)", "no level-0 rows to verify")
        return
    columns = []
    for col in spec["cols"]:
        for value in col.values:
            if value.column not in columns:
                columns.append(value.column)
    bad = []
    for method, g in sub.groupby("method"):
        for column in columns:
            if column not in g.columns:
                bad.append(f"{method}/{column}: missing column")
                continue
            vals = g[column].dropna()
            if len(vals) and float(vals.max() - vals.min()) > 1e-9:
                bad.append(f"{method}/{column}: {vals.min()}..{vals.max()}")
    if bad:
        chk.error(ctx["label"], "(all)",
                  f"level-0 rows disagree across noise names: {bad}")
    else:
        chk.note(f"{ctx['label']}: all {len(sub)} level-0 rows agree across "
                 f"{', '.join(sorted(sub['noise'].unique()))}")


def run_table(name: str, spec: dict) -> TableCheck:
    chk = TableCheck(name, spec)
    for rel in spec["csv"]:
        load_csv(rel)                       # fail once, early, if a source is missing
    header, rows = parse_table(TABLES / name)
    n_labels = spec.get("n_labels")
    if n_labels is None:
        n_labels = len(spec["label_rules"])
    n_cells = n_labels + len(spec["cols"])
    if spec.get("header_check", True) and len(header) != n_cells:
        raise MappingError(f"header has {len(header)} cells, the map describes "
                           f"{n_cells}")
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
        if len(row.cells) != n_cells:
            chk.error(ctx["label"], "(all)",
                      f"line {row.line}: {len(row.cells)} cells, the map "
                      f"describes {n_cells}")
            continue
        if ctx.get("verify_level0"):
            verify_level0(chk, ctx)
        if ctx.get("verify_level0_section"):
            verify_level0_section(chk, ctx, spec)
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
