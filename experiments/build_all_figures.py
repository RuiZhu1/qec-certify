"""Render the full paper figure suite from existing JSON benchmark outputs.

Invokes every plotting script in ``experiments/`` for all present run artifacts in
``--runs-dir``, writes raster (``.png``) and vector (``.pdf``) outputs into ``--out-dir``,
and records provenance in ``figures_manifest.json``.

Usage::

    python experiments/build_all_figures.py --runs-dir runs --out-dir runs/figures --formats png pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

_EXPERIMENTS_DIR = str(Path(__file__).resolve().parent)
if _EXPERIMENTS_DIR not in sys.path:
    sys.path.insert(0, _EXPERIMENTS_DIR)

import plot_m1_scaling  # noqa: E402
import plot_m2_sample_efficiency  # noqa: E402
import plot_m3_structure  # noqa: E402
import plot_m4_mismatch_calibration  # noqa: E402
import plot_m4_window_streaming  # noqa: E402
import plot_m5_bounds_tightness  # noqa: E402
import plot_m6_hybrid_governance  # noqa: E402
import plot_qldpc_tradeoffs  # noqa: E402


@dataclass(frozen=True)
class FigureSpec:
    stem: str
    script: str
    required_inputs: tuple[str, ...]
    build_argv: Callable[[Path, Path, int], list[str]]


FIGURE_SPECS: tuple[FigureSpec, ...] = (
    FigureSpec(
        stem="fig1_m1_scaling",
        script="plot_m1_scaling.py",
        required_inputs=("m1_scaling_depolarizing/baselines.json",),
        build_argv=lambda runs_dir, out, _dpi: [
            str(runs_dir / "m1_scaling_depolarizing/baselines.json"),
            "--out",
            str(out),
        ],
    ),
    FigureSpec(
        stem="fig2_m2_sample_efficiency",
        script="plot_m2_sample_efficiency.py",
        required_inputs=("m2_mlp_d3/mlp_report.json", "m2_mlp_d5/mlp_report.json"),
        build_argv=lambda runs_dir, out, _dpi: [
            str(runs_dir / "m2_mlp_d3/mlp_report.json"),
            str(runs_dir / "m2_mlp_d5/mlp_report.json"),
            "--out",
            str(out),
        ],
    ),
    FigureSpec(
        stem="fig3_m3_structure",
        script="plot_m3_structure.py",
        required_inputs=("m3_biased/baselines.json", "m3_correlated/baselines.json"),
        build_argv=lambda runs_dir, out, _dpi: [
            str(runs_dir / "m3_biased/baselines.json"),
            str(runs_dir / "m3_correlated/baselines.json"),
            "--out",
            str(out),
        ],
    ),
    FigureSpec(
        stem="fig4_m4_window_streaming",
        script="plot_m4_window_streaming.py",
        required_inputs=(
            "m4_window_sweep/paired_analysis.json",
            "m4_overlapping_window_sweep/paired_analysis.json",
            "m4_overlapping_window_long/paired_analysis.json",
        ),
        build_argv=lambda runs_dir, out, dpi: [
            "--delayed",
            str(runs_dir / "m4_window_sweep/paired_analysis.json"),
            "--overlap",
            str(runs_dir / "m4_overlapping_window_sweep/paired_analysis.json"),
            "--long",
            str(runs_dir / "m4_overlapping_window_long/paired_analysis.json"),
            "--dpi",
            str(dpi),
            "--out",
            str(out),
        ],
    ),
    FigureSpec(
        stem="fig5_m4_mismatch_calibration",
        script="plot_m4_mismatch_calibration.py",
        required_inputs=("circuit_mismatch/mismatch.json",),
        build_argv=lambda runs_dir, out, dpi: [
            str(runs_dir / "circuit_mismatch/mismatch.json"),
            "--dpi",
            str(dpi),
            "--out",
            str(out),
        ],
    ),
    FigureSpec(
        stem="fig6_m5_bounds_tightness",
        script="plot_m5_bounds_tightness.py",
        required_inputs=("bounds_benchmark/bounds.json",),
        build_argv=lambda runs_dir, out, dpi: [
            str(runs_dir / "bounds_benchmark/bounds.json"),
            "--dpi",
            str(dpi),
            "--out",
            str(out),
        ],
    ),
    FigureSpec(
        stem="fig7_qldpc_tradeoffs",
        script="plot_qldpc_tradeoffs.py",
        required_inputs=(
            "qldpc_robustness_fresh/sweep.json",
            "qldpc_hardness_predict/hardness_prediction.json",
        ),
        build_argv=lambda runs_dir, out, dpi: [
            "--sweep",
            str(runs_dir / "qldpc_robustness_fresh/sweep.json"),
            "--hardness",
            str(runs_dir / "qldpc_hardness_predict/hardness_prediction.json"),
            "--dpi",
            str(dpi),
            "--out",
            str(out),
        ],
    ),
    FigureSpec(
        stem="fig8_m6_hybrid_governance",
        script="plot_m6_hybrid_governance.py",
        required_inputs=("hybrid_decoder/hybrid.json",),
        build_argv=lambda runs_dir, out, dpi: [
            str(runs_dir / "hybrid_decoder/hybrid.json"),
            "--dpi",
            str(dpi),
            "--out",
            str(out),
        ],
    ),
)

_RUNNERS = {
    "plot_m1_scaling.py": plot_m1_scaling.main,
    "plot_m2_sample_efficiency.py": plot_m2_sample_efficiency.main,
    "plot_m3_structure.py": plot_m3_structure.main,
    "plot_m4_window_streaming.py": plot_m4_window_streaming.main,
    "plot_m4_mismatch_calibration.py": plot_m4_mismatch_calibration.main,
    "plot_m5_bounds_tightness.py": plot_m5_bounds_tightness.main,
    "plot_qldpc_tradeoffs.py": plot_qldpc_tradeoffs.main,
    "plot_m6_hybrid_governance.py": plot_m6_hybrid_governance.main,
}


def _extract_git_commit(path: Path) -> str | None:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(payload, dict) and isinstance(payload.get("git_commit"), str):
        return payload["git_commit"]
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/figures"))
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict] = []
    missing_specs: list[str] = []

    for spec in FIGURE_SPECS:
        input_paths = [args.runs_dir / rel for rel in spec.required_inputs]
        missing = [str(p) for p in input_paths if not p.is_file()]
        if missing:
            print(f"[skip] {spec.stem}: missing {', '.join(missing)}")
            missing_specs.append(spec.stem)
            manifest_entries.append(
                {
                    "stem": spec.stem,
                    "script": spec.script,
                    "status": "skipped_missing_inputs",
                    "missing_inputs": missing,
                    "outputs": [],
                }
            )
            continue

        runner = _RUNNERS[spec.script]
        outputs: list[str] = []
        for fmt in args.formats:
            out_path = args.out_dir / f"{spec.stem}.{fmt.lstrip('.')}"
            runner(spec.build_argv(args.runs_dir, out_path, args.dpi))
            plt.close("all")
            outputs.append(str(out_path))

        source_commits = {
            rel: _extract_git_commit(args.runs_dir / rel) for rel in spec.required_inputs
        }
        manifest_entries.append(
            {
                "stem": spec.stem,
                "script": spec.script,
                "status": "rendered",
                "inputs": [str(p) for p in input_paths],
                "outputs": outputs,
                "source_commits": source_commits,
            }
        )

    manifest_path = args.out_dir / "figures_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "runs_dir": str(args.runs_dir),
                "out_dir": str(args.out_dir),
                "formats": list(args.formats),
                "dpi": args.dpi,
                "figures": manifest_entries,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {manifest_path}")

    if args.strict and missing_specs:
        raise SystemExit(f"Missing inputs for strict build: {', '.join(missing_specs)}")


if __name__ == "__main__":
    main()
