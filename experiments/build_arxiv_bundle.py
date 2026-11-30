"""Compile ``paper/main.tex`` with BibTeX and build a self-contained arXiv tarball.

Copies vector PDF figures from ``--figures-dir`` into ``paper/figures/``, runs
``pdflatex -> bibtex -> pdflatex -> pdflatex``, checks LaTeX/BibTeX logs for undefined
references or citations, and writes ``--out-tar`` containing ``main.tex``, ``main.bbl``,
``references.bib``, and ``figures/*.pdf``.

Usage::

    python experiments/build_arxiv_bundle.py --paper-dir paper \\
        --figures-dir runs/figures --out-tar runs/arxiv_submission.tar.gz
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

REQUIRED_FIGURES: tuple[str, ...] = (
    "fig1_m1_scaling.pdf",
    "fig2_m2_sample_efficiency.pdf",
    "fig3_m3_structure.pdf",
    "fig4_m4_window_streaming.pdf",
    "fig5_m4_mismatch_calibration.pdf",
    "fig6_m5_bounds_tightness.pdf",
    "fig7_qldpc_tradeoffs.pdf",
    "fig8_m6_hybrid_governance.pdf",
)

_LOG_ERROR_PATTERNS = (
    re.compile(r"There were undefined references"),
    re.compile(r"There were undefined citations"),
    re.compile(r"Reference `[^']+' on page .* undefined"),
    re.compile(r"Citation `[^']+' on page .* undefined"),
)

_BLG_ERROR_PATTERNS = (
    re.compile(r"Warning--I didn't find a database entry for"),
    re.compile(r"I found no \\citation commands"),
    re.compile(r"I found no \\bibdata command"),
)


def stage_figures(figures_dir: Path, paper_dir: Path) -> list[Path]:
    """Copy required figure PDFs from ``figures_dir`` into ``paper_dir / 'figures'``."""
    target_dir = paper_dir / "figures"
    target_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    missing = [name for name in REQUIRED_FIGURES if not (figures_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required figure PDF(s) in {figures_dir}: {', '.join(missing)}"
        )
    for name in REQUIRED_FIGURES:
        src = figures_dir / name
        dst = target_dir / name
        shutil.copy2(src, dst)
        staged.append(dst)
    return staged


def _run_cmd(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-40:])
        raise RuntimeError(f"Command {' '.join(cmd)} failed (rc={proc.returncode}):\n{tail}")


def check_logs(paper_dir: Path, tex_stem: str = "main") -> None:
    """Inspect ``.log`` and ``.blg`` files and fail on undefined references or citations."""
    log_path = paper_dir / f"{tex_stem}.log"
    blg_path = paper_dir / f"{tex_stem}.blg"
    if not log_path.is_file():
        raise FileNotFoundError(f"Expected LaTeX log at {log_path}")
    log_text = log_path.read_text(errors="replace")
    for pattern in _LOG_ERROR_PATTERNS:
        match = pattern.search(log_text)
        if match:
            raise RuntimeError(f"LaTeX log check failed ({match.group(0)}) in {log_path}")
    if blg_path.is_file():
        blg_text = blg_path.read_text(errors="replace")
        for pattern in _BLG_ERROR_PATTERNS:
            match = pattern.search(blg_text)
            if match:
                raise RuntimeError(f"BibTeX log check failed ({match.group(0)}) in {blg_path}")


def compile_manuscript(paper_dir: Path, tex_stem: str = "main") -> Path:
    """Compile ``paper_dir / f'{tex_stem}.tex'`` with ``pdflatex`` + ``bibtex``."""
    for tool in ("pdflatex", "bibtex"):
        if shutil.which(tool) is None:
            raise FileNotFoundError(f"Required TeX tool not found on PATH: {tool}")

    tex_name = f"{tex_stem}.tex"
    if not (paper_dir / tex_name).is_file():
        raise FileNotFoundError(f"Manuscript source not found: {paper_dir / tex_name}")

    pdf_cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name]
    _run_cmd(pdf_cmd, cwd=paper_dir)
    _run_cmd(["bibtex", tex_stem], cwd=paper_dir)
    _run_cmd(pdf_cmd, cwd=paper_dir)
    _run_cmd(pdf_cmd, cwd=paper_dir)

    check_logs(paper_dir, tex_stem=tex_stem)

    pdf_path = paper_dir / f"{tex_stem}.pdf"
    bbl_path = paper_dir / f"{tex_stem}.bbl"
    if not pdf_path.is_file() or not pdf_path.read_bytes().startswith(b"%PDF-"):
        raise RuntimeError(f"Invalid or missing compiled PDF at {pdf_path}")
    if not bbl_path.is_file() or bbl_path.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty bibliography at {bbl_path}")
    return pdf_path


def create_arxiv_tarball(paper_dir: Path, out_tar: Path, tex_stem: str = "main") -> Path:
    """Package LaTeX sources, optional compiled ``.bbl``, and figures into ``out_tar``."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    candidates = [
        paper_dir / f"{tex_stem}.tex",
        paper_dir / "references.bib",
        *(paper_dir / "figures" / name for name in REQUIRED_FIGURES),
    ]
    bbl_path = paper_dir / f"{tex_stem}.bbl"
    if bbl_path.is_file():
        candidates.append(bbl_path)

    for src in candidates:
        if not src.is_file():
            raise FileNotFoundError(f"Required tarball member missing: {src}")

    with tarfile.open(out_tar, "w:gz") as tf:
        for src in candidates:
            arcname = src.relative_to(paper_dir).as_posix()
            tf.add(src, arcname=arcname)
    return out_tar


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    parser.add_argument("--figures-dir", type=Path, default=Path("runs/figures"))
    parser.add_argument("--out-tar", type=Path, default=Path("runs/arxiv_submission.tar.gz"))
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args(argv)

    stage_figures(args.figures_dir, args.paper_dir)
    if not args.skip_compile:
        pdf_path = compile_manuscript(args.paper_dir)
        print(f"wrote {pdf_path}")
    tar_path = create_arxiv_tarball(args.paper_dir, args.out_tar)
    print(f"wrote {tar_path}")


if __name__ == "__main__":
    main()
