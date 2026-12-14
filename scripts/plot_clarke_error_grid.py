# -*- coding: utf-8 -*-
"""
RELIEF-T1D: Clarke Error Grid Figures

Plots the Clarke Error Grid (CEG) heatmap of saved predictions, or the empty grid, with the same plotting code as the
training pipeline (`src/evaluation/metrics.py`). The predictions file must have the columns 'y_test' (reference
glucose, mg/dL) and 'y_predict' (predicted glucose, mg/dL), as the files in `results/predictions/` of an experiment.

The code version (git commit, flagged when there are uncommitted changes) and the name of the predictions file are
stored in the metadata of every figure file. Existing files are never overwritten unless `--overwrite` is given.

Examples:
    Figure of the out-of-fold predictions of an experiment, as PNG and PDF (the formats of the training pipeline):
        python scripts/plot_clarke_error_grid.py --predictions <experiment>/results/predictions/predictions.parquet
            --output-dir figures

    Same figure as SVG, for web pages:
        python scripts/plot_clarke_error_grid.py --predictions <...>/predictions.parquet --output-dir figures
            --formats svg

    Fully vector heatmap, only for a publisher that does not accept images embedded in vector figures
    (files of tens of MB):
        python scripts/plot_clarke_error_grid.py --predictions <...>/predictions.parquet --output-dir figures
            --formats pdf --vector-heatmap

    Several figures with the same colour scale, so that their densities can be compared:
        python scripts/plot_clarke_error_grid.py --predictions <...>/predictions.parquet --output-dir figures
            --name ceg_model_a --color-range 1 2000

    Empty grid (zone boundaries and labels only):
        python scripts/plot_clarke_error_grid.py --empty --output-dir figures
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import (CEG_FIGURE_FORMATS, DEFAULT_CEG_FIGURE_FORMATS, clarke_error_grid_as_heatmap,
                                    plot_empty_clarke_error_grid)

PREDICTION_COLUMNS = ['y_test', 'y_predict']


def parse_arguments() -> argparse.Namespace:
    """Parses the command line arguments."""
    parser = argparse.ArgumentParser(
        description="Plots the Clarke Error Grid of saved predictions, or the empty grid.",
        epilog="Examples are given in the docstring of this script.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions", type=Path,
                        help="Parquet file with the columns 'y_test' and 'y_predict' (mg/dL).")
    source.add_argument("--empty", action="store_true",
                        help="Plot the grid without data (zone boundaries and labels only).")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory where the figures are saved (created if missing).")
    parser.add_argument("--name",
                        help="File name of the figures, without extension. Defaults to 'ceg', or 'ceg_empty' "
                             "with --empty.")
    parser.add_argument("--formats", nargs="+", choices=CEG_FIGURE_FORMATS, default=list(DEFAULT_CEG_FIGURE_FORMATS),
                        help="Formats of the figure. Defaults to: %(default)s.")
    parser.add_argument("--vector-heatmap", action="store_true",
                        help="Store the heatmap as vector graphics in PDF and SVG instead of an embedded image. "
                             "Only for publishers that do not accept images in vector figures: files of tens of "
                             "MB, without more detail.")
    parser.add_argument("--color-range", nargs=2, type=float, metavar=("MIN", "MAX"),
                        help="Number of predictions per bin at both ends of the logarithmic colour scale "
                             "(MIN >= 1). Use the same range in several figures to compare their densities. "
                             "Defaults to 1 and the maximum of the figure.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing figure files.")
    args = parser.parse_args()

    if args.empty and (args.vector_heatmap or args.color_range):
        parser.error("--vector-heatmap and --color-range only apply to figures of predictions, not to --empty.")
    if args.color_range and not 1 <= args.color_range[0] < args.color_range[1]:
        parser.error("--color-range needs 1 <= MIN < MAX.")
    return args


def describe_code_version() -> str:
    """
    Describes the version of the code that plots the figure, for the figure metadata.

    Returns:
        str: Git commit of the project, flagged when the working tree has uncommitted changes, or a note when git
            is not available.
    """
    def run_git(*args):
        return subprocess.check_output(["git", *args], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL).decode().strip()

    try:
        commit = run_git("rev-parse", "HEAD")
        dirty = bool(run_git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        return "code version unknown (git not available)"
    return f"commit {commit}" + (" with uncommitted changes" if dirty else "")


def load_predictions(path: Path) -> pd.DataFrame:
    """
    Reads the reference and predicted glucose values of a predictions file.

    Args:
        path (Path): Parquet file with the columns 'y_test' and 'y_predict'.

    Returns:
        pd.DataFrame: The two columns.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a column is missing, the file has no rows or a value is missing.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {path}")
    df = pd.read_parquet(path)
    missing = [col for col in PREDICTION_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Columns {missing} not found in {path.name}: {list(df.columns)}")
    df = df[PREDICTION_COLUMNS]
    if df.empty:
        raise ValueError(f"{path.name} has no predictions.")
    if df.isna().any().any():
        raise ValueError(f"{path.name} has missing values in {PREDICTION_COLUMNS}.")
    return df


def main() -> None:
    args = parse_arguments()
    name = args.name or ("ceg_empty" if args.empty else "ceg")

    existing = [args.output_dir / f"{name}.{fmt}" for fmt in dict.fromkeys(args.formats)
                if (args.output_dir / f"{name}.{fmt}").exists()]
    if existing and not args.overwrite:
        sys.exit(f"Files already exist: {[str(path) for path in existing]}. Use --overwrite or another --name.")

    code_version = describe_code_version()
    if args.empty:
        saved_paths = plot_empty_clarke_error_grid(
            str(args.output_dir), name, args.formats,
            figure_description=f"Empty Clarke Error Grid. Plotted with RELIEF-T1D Core, {code_version}.")
    else:
        df = load_predictions(args.predictions)
        vmin, vmax = args.color_range if args.color_range else (None, None)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        clarke_error_grid_as_heatmap(
            ref_values=df['y_test'], pred_values=df['y_predict'], figure_name=name, plot_dir=str(args.output_dir),
            vmin_manual=vmin, vmax_manual=vmax, show_plot=True, formats=args.formats,
            rasterize_heatmap=not args.vector_heatmap,
            figure_description=(f"Clarke Error Grid of {len(df)} predictions from '{args.predictions.name}'. "
                                f"Plotted with RELIEF-T1D Core, {code_version}."))
        saved_paths = [str(args.output_dir / f"{name}.{fmt}") for fmt in dict.fromkeys(args.formats)]
        print(f"Predictions: {len(df)} from {args.predictions.name}")

    print(f"Code: {code_version}")
    if "uncommitted" in code_version:
        print("WARNING: the working tree has uncommitted changes, so the recorded commit does not match the code.")
    for path in saved_paths:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
