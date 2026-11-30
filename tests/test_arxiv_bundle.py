"""Tests for the arXiv LaTeX manuscript, bibliography consistency, and submission bundler."""

from __future__ import annotations

import re
import shutil
import sys
import tarfile
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

import build_all_figures  # noqa: E402
import build_arxiv_bundle  # noqa: E402

PAPER_DIR = ROOT / "paper"


def _cited_keys(tex: str) -> set[str]:
    keys: set[str] = set()
    for match in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for key in match.group(1).split(","):
            stripped = key.strip()
            if stripped:
                keys.add(stripped)
    return keys


def _bib_keys(bib: str) -> set[str]:
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))


def test_manuscript_citations_labels_and_figures_are_consistent() -> None:
    tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    bib = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")

    # 1. Every \includegraphics path matches the canonical build_all_figures PDF stems.
    included = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex))
    expected_figs = {f"figures/{spec.stem}.pdf" for spec in build_all_figures.FIGURE_SPECS}
    assert included == expected_figs
    assert set(build_arxiv_bundle.REQUIRED_FIGURES) == {
        f"{spec.stem}.pdf" for spec in build_all_figures.FIGURE_SPECS
    }

    # 2. Every \cite key exists in references.bib and no uncited bibliography entries linger.
    cited = _cited_keys(tex)
    defined = _bib_keys(bib)
    assert cited, "Manuscript must cite bibliography entries"
    assert cited == defined, (
        f"Citation/bib mismatch: missing={sorted(cited - defined)}, "
        f"uncited={sorted(defined - cited)}"
    )

    # 3. Every \ref or \eqref target has a matching \label.
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    assert refs, "Manuscript should cross-reference figures, tables, sections, or equations"
    assert refs <= labels, f"Undefined LaTeX references: {sorted(refs - labels)}"


def test_build_arxiv_bundle_skip_compile_stages_tarball(tmp_path: Path) -> None:
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    shutil.copy2(PAPER_DIR / "main.tex", paper_dir / "main.tex")
    shutil.copy2(PAPER_DIR / "references.bib", paper_dir / "references.bib")

    figs_dir = tmp_path / "figs"
    figs_dir.mkdir()
    for name in build_arxiv_bundle.REQUIRED_FIGURES:
        (figs_dir / name).write_bytes(b"%PDF-1.4\n%%EOF\n")

    out_tar = tmp_path / "bundle.tar.gz"
    build_arxiv_bundle.main(
        [
            "--paper-dir",
            str(paper_dir),
            "--figures-dir",
            str(figs_dir),
            "--out-tar",
            str(out_tar),
            "--skip-compile",
        ]
    )

    assert out_tar.is_file()
    with tarfile.open(out_tar, "r:gz") as tf:
        members = set(tf.getnames())
    expected = {
        "main.tex",
        "references.bib",
        *(f"figures/{name}" for name in build_arxiv_bundle.REQUIRED_FIGURES),
    }
    assert members == expected


@pytest.mark.skipif(
    shutil.which("pdflatex") is None or shutil.which("bibtex") is None,
    reason="TeX toolchain (pdflatex/bibtex) not installed",
)
def test_build_arxiv_bundle_compiles_latex_when_available(tmp_path: Path) -> None:
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    shutil.copy2(PAPER_DIR / "main.tex", paper_dir / "main.tex")
    shutil.copy2(PAPER_DIR / "references.bib", paper_dir / "references.bib")

    figs_dir = tmp_path / "figs"
    figs_dir.mkdir()
    for name in build_arxiv_bundle.REQUIRED_FIGURES:
        fig, ax = plt.subplots(figsize=(3.0, 1.5))
        ax.plot([0, 1], [0, 1])
        fig.savefig(figs_dir / name)
        plt.close(fig)

    out_tar = tmp_path / "arxiv_submission.tar.gz"
    build_arxiv_bundle.main(
        [
            "--paper-dir",
            str(paper_dir),
            "--figures-dir",
            str(figs_dir),
            "--out-tar",
            str(out_tar),
        ]
    )

    pdf_path = paper_dir / "main.pdf"
    assert pdf_path.is_file()
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    assert (paper_dir / "main.bbl").stat().st_size > 100

    with tarfile.open(out_tar, "r:gz") as tf:
        members = set(tf.getnames())
    assert {"main.tex", "main.bbl", "references.bib"} <= members
    for name in build_arxiv_bundle.REQUIRED_FIGURES:
        assert f"figures/{name}" in members
