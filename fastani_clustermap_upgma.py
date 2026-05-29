#!/usr/bin/env python3

import argparse
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["font.family"] = "DejaVu Sans"
mpl.rcParams["text.usetex"] = False

import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


def read_fastani_matrix(path, sep=None):
    """
    Read a FastANI matrix from CSV/TSV.
    If sep is None, infer separator from file extension.
    """
    if sep is None:
        if path.lower().endswith(".tsv") or path.lower().endswith(".txt"):
            sep = "\t"
        else:
            sep = ","

    df = pd.read_csv(path, sep=sep, index_col=0)

    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()

    df = df.apply(pd.to_numeric, errors="coerce")

    if df.shape[0] != df.shape[1]:
        raise ValueError(f"Input matrix must be square. Found shape: {df.shape}")

    if set(df.index) != set(df.columns):
        raise ValueError("Row and column labels do not match. The matrix must have the same taxa in rows and columns.")

    df = df.reindex(index=df.index, columns=df.index)

    return df


def prepare_ani_matrix(df):
    """
    Prepare ANI matrix for clustering and plotting.
    - Symmetrize matrix
    - Fill diagonal with 100.0
    """
    df = (df + df.T) / 2.0
    np.fill_diagonal(df.values, 100.0)
    return df


def build_upgma_linkage(ani_df):
    """
    Convert ANI similarity to distance and compute UPGMA linkage.
    distance = 100 - ANI
    """
    dist = 100.0 - ani_df.values
    np.fill_diagonal(dist, 0.0)

    if np.isnan(dist).any():
        raise ValueError("Distance matrix contains NaN values. Please clean or fill missing ANI values before clustering.")

    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    return Z


def make_clustermap(
    ani_df,
    row_linkage,
    col_linkage,
    output_svg,
    output_png=None,
    vmin=93.3,
    vmax=100.0,
    cmap="viridis",
    figsize=(24, 22),
    fontsize=5,
    cbar_pos=(0.93, 0.22, 0.018, 0.50),
    dendrogram_ratio=(0.10, 0.10),
    title=None,
):
    sns.set_theme(context="paper", style="white")

    cg = sns.clustermap(
        ani_df,
        row_linkage=row_linkage,
        col_linkage=col_linkage,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        figsize=figsize,
        linewidths=0,
        xticklabels=True,
        yticklabels=True,
        dendrogram_ratio=dendrogram_ratio,
        cbar_pos=cbar_pos,
        cbar_kws={"label": "ANI"},
    )

    cg.ax_heatmap.set_xlabel("")
    cg.ax_heatmap.set_ylabel("")

    for tick in cg.ax_heatmap.get_xticklabels():
        tick.set_rotation(90)
        tick.set_fontsize(fontsize)
        tick.set_fontfamily("DejaVu Sans")

    for tick in cg.ax_heatmap.get_yticklabels():
        tick.set_fontsize(fontsize)
        tick.set_fontfamily("DejaVu Sans")

    cg.cax.set_ylabel("ANI", rotation=270, labelpad=12)

    if title:
        cg.fig.suptitle(title, y=1.02)

    cg.fig.savefig(output_svg, format="svg", bbox_inches="tight")

    if output_png:
        cg.fig.savefig(output_png, dpi=300, bbox_inches="tight")

    plt.close(cg.fig)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a FastANI clustermap with UPGMA clustering and editable-text SVG output."
    )
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Input ANI matrix file in CSV or TSV format."
    )
    parser.add_argument(
        "--sep",
        default=None,
        help="Field separator. Use ',' for CSV or '\\t' for TSV. Default: inferred from extension."
    )
    parser.add_argument(
        "-o", "--output-svg",
        default="fastani_clustermap_upgma.svg",
        help="Output SVG filename."
    )
    parser.add_argument(
        "--output-png",
        default="fastani_clustermap_upgma.png",
        help="Optional PNG output filename."
    )
    parser.add_argument(
        "--vmin",
        type=float,
        default=93.3,
        help="Minimum value for color scale."
    )
    parser.add_argument(
        "--vmax",
        type=float,
        default=100.0,
        help="Maximum value for color scale."
    )
    parser.add_argument(
        "--cmap",
        default="viridis",
        help="Colormap name."
    )
    parser.add_argument(
        "--fig-width",
        type=float,
        default=24,
        help="Figure width in inches."
    )
    parser.add_argument(
        "--fig-height",
        type=float,
        default=22,
        help="Figure height in inches."
    )
    parser.add_argument(
        "--fontsize",
        type=float,
        default=5,
        help="Tick label font size."
    )
    parser.add_argument(
        "--cbar-pos",
        default="0.93,0.22,0.018,0.50",
        help="Colorbar position as left,bottom,width,height."
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional figure title."
    )

    args = parser.parse_args()

    cbar_pos = tuple(float(x) for x in args.cbar_pos.split(","))
    if len(cbar_pos) != 4:
        raise ValueError("--cbar-pos must contain four comma-separated values: left,bottom,width,height")

    df = read_fastani_matrix(args.input, sep=args.sep)
    df = prepare_ani_matrix(df)

    Z = build_upgma_linkage(df)

    make_clustermap(
        ani_df=df,
        row_linkage=Z,
        col_linkage=Z,
        output_svg=args.output_svg,
        output_png=args.output_png,
        vmin=args.vmin,
        vmax=args.vmax,
        cmap=args.cmap,
        figsize=(args.fig_width, args.fig_height),
        fontsize=args.fontsize,
        cbar_pos=cbar_pos,
        title=args.title,
    )


if __name__ == "__main__":
    main()
