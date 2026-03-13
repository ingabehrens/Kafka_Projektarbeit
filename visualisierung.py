import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba

from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


FARBEN = {
    "Kafka":   "#1a1a2e",
    "ChatGPT": "#e63946",
    "Claude":  "#457b9d",
    "Gemini":  "#2a9d8f",
}

def _autor_farbe(autor: str) -> str:
    return FARBEN.get(autor, "#888888")


def _setup_stil():
    plt.rcParams.update({
        "font.family":        "serif",
        "font.serif":         ["Georgia", "Times New Roman", "DejaVu Serif"],
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.grid":          False,
        "figure.facecolor":   "#fafaf8",
        "axes.facecolor":     "#fafaf8",
        "text.color":         "#1a1a2e",
        "axes.labelcolor":    "#1a1a2e",
        "xtick.color":        "#444444",
        "ytick.color":        "#444444",
    })


# 1. Dendrogramm


def plot_dendrogramm(
    linkage_matrix: np.ndarray,
    labels: list[str],
    metadata: dict,
    methode: str = "Classic Delta",
    speicherpfad: str | None = None,
    ax=None,
) -> plt.Figure:
    _setup_stil()

    kurz_labels = [metadata[l]["label"] if l in metadata else l for l in labels]
    autoren = [metadata[l]["autor"] if l in metadata else "LLM" for l in labels]

    eigene_fig = ax is None
    if eigene_fig:
        fig, ax = plt.subplots(figsize=(10, max(5, len(labels) * 0.7)))
        fig.patch.set_facecolor("#fafaf8")
    else:
        fig = ax.get_figure()

    dend = dendrogram(
        linkage_matrix,
        labels=kurz_labels,
        orientation="left",
        ax=ax,
        color_threshold=0,
        above_threshold_color="#aaaaaa",
        leaf_font_size=10,
    )

    label_reihenfolge = dend["ivl"]
    for tick_label in ax.get_yticklabels():
        txt = tick_label.get_text()
        autor = "LLM"
        for lid, m in metadata.items():
            if m["label"] == txt:
                autor = m["autor"]
                break
        tick_label.set_color(_autor_farbe(autor))
        tick_label.set_fontweight("bold" if autor == "Kafka" else "normal")

    ax.set_xlabel("Burrows' Delta (Distanz)", fontsize=11)
    ax.set_title(
        f"Stilometrisches Clustering – {methode}",
        fontsize=14, fontweight="bold", pad=15, color="#1a1a2e"
    )

    legendeneintraege = []
    gesehene_autoren = set()
    for m in metadata.values():
        a = m["autor"]
        if a not in gesehene_autoren:
            legendeneintraege.append(
                mpatches.Patch(color=_autor_farbe(a), label=a)
            )
            gesehene_autoren.add(a)
    ax.legend(
        handles=legendeneintraege,
        loc="lower right",
        frameon=True,
        framealpha=0.9,
        fontsize=10,
    )

    if eigene_fig:
        plt.tight_layout()
        if speicherpfad:
            fig.savefig(speicherpfad, dpi=150, bbox_inches="tight")
        return fig
    return fig


# 2. PCA-Plot

def plot_pca(
    df: pd.DataFrame,
    metadata: dict,
    speicherpfad: str | None = None,
    ax=None,
) -> plt.Figure:
    """
    PCA-Projektion in 2D.
    """
    _setup_stil()

    X = StandardScaler().fit_transform(df.values)
    pca = PCA(n_components=2)
    koord = pca.fit_transform(X)
    var = pca.explained_variance_ratio_

    eigene_fig = ax is None
    if eigene_fig:
        fig, ax = plt.subplots(figsize=(9, 7))
        fig.patch.set_facecolor("#fafaf8")
    else:
        fig = ax.get_figure()

    for i, text_id in enumerate(df.index):
        m = metadata.get(text_id, {"autor": "LLM", "label": text_id})
        autor = m["autor"]
        farbe = _autor_farbe(autor)
        marker = "o" if autor == "Kafka" else "*"
        groesse = 120 if autor == "Kafka" else 220

        ax.scatter(
            koord[i, 0], koord[i, 1],
            c=farbe, marker=marker, s=groesse,
            zorder=3, alpha=0.9,
            edgecolors="white", linewidths=0.8,
        )
        ax.annotate(
            m["label"],
            (koord[i, 0], koord[i, 1]),
            xytext=(6, 4), textcoords="offset points",
            fontsize=8, color=farbe, alpha=0.9,
        )

    ax.axhline(0, color="#cccccc", linewidth=0.7, zorder=1)
    ax.axvline(0, color="#cccccc", linewidth=0.7, zorder=1)

    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}% Varianz)", fontsize=11)
    ax.set_ylabel(f"PC2 ({var[1]*100:.1f}% Varianz)", fontsize=11)
    ax.set_title(
        "PCA des stilistischen Merkmalraums",
        fontsize=14, fontweight="bold", pad=15, color="#1a1a2e"
    )

    legendeneintraege = []
    gesehene = set()
    for m in metadata.values():
        a = m["autor"]
        if a not in gesehene:
            mk = "o" if a == "Kafka" else "*"
            legendeneintraege.append(
                plt.scatter([], [], c=_autor_farbe(a), marker=mk,
                            s=100, label=a, edgecolors="white", linewidths=0.5)
            )
            gesehene.add(a)
    ax.legend(
        handles=legendeneintraege, loc="best",
        frameon=True, framealpha=0.9, fontsize=10
    )

    if eigene_fig:
        plt.tight_layout()
        if speicherpfad:
            fig.savefig(speicherpfad, dpi=150, bbox_inches="tight")
        return fig
    return fig
