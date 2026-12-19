"""Generate the Elsevier (Pattern Recognition) version of the manuscript.

The IEEEtran file `main.tex` remains the single source of truth. This script
extracts its abstract and body and wraps them in an elsarticle front matter,
so the two versions never diverge in content. Figure widths and table scaling
are adapted to the single-column Elsevier layout.
"""
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
src = (PAPER / "main.tex").read_text()

abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, re.S).group(1).strip()
# carry every theorem environment declared in the IEEE preamble over to Elsevier
theorems = "\n".join(re.findall(r"^\\newtheorem\{.*$", src, re.M))
body = src[src.index(r"\section{Introduction}"):src.index(r"\bibliographystyle")]
body = body.replace(r"[width=\columnwidth]", r"[width=0.55\textwidth]")
body = body.replace(r"\begin{table}[t]", r"\begin{table}[!htbp]").replace(r"\begin{figure}[t]", r"\begin{figure}[!htbp]")
body = body.replace(r"\resizebox{\columnwidth}{!}",
                    r"\resizebox{\ifdim\width>\columnwidth \columnwidth\else\width\fi}{!}")
# the two-line scatter-matrix display is slightly too wide in 12pt Elsevier preprint
body = body.replace(r"""\begin{align}
S_w &= \frac{1}{n}\sum_{c=1}^{C}\sum_{x\in c}(x-\mu_c)(x-\mu_c)^\top, \\
S_b &= \frac{1}{n}\sum_{c=1}^{C} n_c(\mu_c-\mu)(\mu_c-\mu)^\top ,
\end{align}""", r"""{\small
\begin{align}
S_w &= \frac{1}{n}\sum_{c=1}^{C}\sum_{x\in c}(x-\mu_c)(x-\mu_c)^\top, \\
S_b &= \frac{1}{n}\sum_{c=1}^{C} n_c(\mu_c-\mu)(\mu_c-\mu)^\top ,
\end{align}
}""")

TEMPLATE = r"""\documentclass[preprint,12pt,number]{elsarticle}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\usepackage{amsthm}
@THEOREMS@

\graphicspath{{figures/}}
\journal{Pattern Recognition}
\setlength{\emergencystretch}{3em}

\begin{document}

\begin{frontmatter}

\title{Robustness of PCA and LDA to Noise in Image Data: Statistical Validation, Cross-Dataset Evidence and Noise-Aware Shrinkage}

\author[iug]{Mahmoud Waleed Khalil\corref{cor1}}
\ead{makhalil@ucas.edu.ps}
\author[iug]{Mohammed Alhanjouri}
\ead{mhanjouri@iugaza.edu.ps}
\cortext[cor1]{Corresponding author.}
\affiliation[iug]{organization={Department of Computer Engineering, Faculty of Engineering, Islamic University of Gaza}, city={Gaza}, country={Palestine}}

\begin{abstract}
@ABSTRACT@
\end{abstract}

\begin{keyword}
PCA \sep LDA \sep robustness \sep image noise \sep digit recognition \sep face recognition \sep subspace methods \sep shrinkage \sep biometric image discrimination
\end{keyword}

\end{frontmatter}

@BODY@
\bibliographystyle{elsarticle-num}
\bibliography{references}

\end{document}
"""

out = (TEMPLATE.replace("@ABSTRACT@", abstract)
       .replace("@BODY@", body)
       .replace("@THEOREMS@", theorems))
(PAPER / "main_elsevier.tex").write_text(out)
print("wrote", PAPER / "main_elsevier.tex", len(out), "chars")
