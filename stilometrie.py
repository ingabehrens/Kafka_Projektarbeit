import os
import re
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize

# sicherstellen, dass der Tokenizer‑Datensatz existiert
nltk.download("punkt", quiet=True)

# 1. Textvorbereitung

def bereinige_text(text: str) -> str:
    """Entfernt Header/Footer und normalisiert Whitespace."""
    # Gutenberg-Header entfernen
    start_marker = re.search(
        r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG", text, re.IGNORECASE
    )
    end_marker = re.search(
        r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG", text, re.IGNORECASE
    )
    if start_marker:
        text = text[start_marker.end():]
    if end_marker:
        text = text[: end_marker.start()]

    # Überschriften-Zeilen (alle Großbuchstaben, kurz) entfernen
    text = re.sub(r"\n[A-ZÄÖÜ\s]{2,40}\n", "\n", text)
    # Mehrfache Leerzeilen normalisieren
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenisiere(text: str, sprache: str = "german") -> list[str]:
    """Tokenisiert mit NLTK und normalisiert (Kleinbuchstaben, nur Wörter)."""
    text = bereinige_text(text)
    tokens = word_tokenize(text.lower(), language=sprache)
    tokens = [t for t in tokens if re.match(r"^[a-zäöüß]+$", t, re.UNICODE)]
    return tokens


# 2. Korpus laden

def lade_text(pfad: str | Path) -> str:
    """Liest eine Textdatei."""
    pfad = Path(pfad)
    try:
        return pfad.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return pfad.read_text(encoding="latin-1")


def lade_korpus(
    kafka_verzeichnis: str | Path = "corpus/kafka",
    llm_verzeichnis: str | Path = "corpus/llm",
    mfw: int = 500,
) -> tuple[pd.DataFrame, dict]:
    """
    Lädt alle Texte aus beiden Verzeichnissen und gibt zurück:
      - DataFrame: Zeilen = Texte, Spalten = relative Wortfrequenzen (MFW)
      - metadata: dict mit Label, Autor, Dateipfad pro Text-ID
    """
    kafka_dir = Path(kafka_verzeichnis)
    llm_dir = Path(llm_verzeichnis)

    texte = {}

    # Kafka-Texte
    for datei in sorted(kafka_dir.glob("*.txt")):
        text_id = datei.stem
        roh = lade_text(datei)
        tokens = tokenisiere(roh)
        texte[text_id] = {
            "tokens": tokens,
            "label": f"Kafka – {datei.stem.replace('_', ' ').title()}",
            "autor": "Kafka",
            "pfad": str(datei),
        }

    # LLM-Texte
    for datei in sorted(llm_dir.glob("*.txt")):
        text_id = f"LLM_{datei.stem}"
        roh = lade_text(datei)
        tokens = tokenisiere(roh)

        # Modellname aus Dateiname extrahieren
        modell = _extrahiere_modell(datei.stem)
        texte[text_id] = {
            "tokens": tokens,
            "label": f"{modell} – {datei.stem.replace('_', ' ').title()}",
            "autor": modell,
            "pfad": str(datei),
        }

    if not texte:
        raise ValueError(
            "Keine Texte gefunden."
        )

    # MFW über gesamten Korpus bestimmen
    alle_tokens = [t for d in texte.values() for t in d["tokens"]]
    haeufigste = [w for w, _ in Counter(alle_tokens).most_common(mfw)]

    # Relative Frequenzmatrix aufbauen
    zeilen = {}
    for text_id, daten in texte.items():
        gesamt = len(daten["tokens"])
        counter = Counter(daten["tokens"])
        zeilen[text_id] = {w: counter.get(w, 0) / gesamt for w in haeufigste}

    df = pd.DataFrame(zeilen).T
    df.index.name = "text_id"

    metadata = {tid: {k: v for k, v in d.items() if k != "tokens"} for tid, d in texte.items()}

    print(f"Korpus: {len(texte)} Texte, {mfw} MFW")
    for tid, m in metadata.items():
        n_tokens = len(texte[tid]["tokens"])
        print(f"  {m['label']}: {n_tokens:,} Tokens")

    return df, metadata


def _extrahiere_modell(dateiname: str) -> str:
    name_lower = dateiname.lower()
    if "chatgpt" in name_lower or "gpt" in name_lower:
        return "ChatGPT 5.4"
    elif "claude" in name_lower:
        return "Claude Sonnet 6.4"
    elif "gemini" in name_lower:
        return "Gemini 3.1 Pro"
    else:
        return "LLM"


# 3. Burrows' Delta

def berechne_delta(
    df: pd.DataFrame,
    methode: str = "classic",
) -> pd.DataFrame:
    """
    Berechnet Burrows' Delta zwischen allen Textpaaren.

    Methoden:
      - "classic"  : originales Delta (z-score-normalisiert, Manhattan)
      - "cosine"   : Cosine Delta (z-scores, dann Cosine-Distanz)

    Gibt eine quadratische Distanzmatrix zurück.
    """
    X = df.values.astype(float)
    labels = list(df.index)
    n = len(labels)

    if methode == "classic":
        # Normalisierung über alle Texte
        mu = X.mean(axis=0)
        sigma = X.std(axis=0)
        sigma[sigma == 0] = 1 
        Z = (X - mu) / sigma
        distanz = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                distanz[i, j] = np.mean(np.abs(Z[i] - Z[j]))

    elif methode == "cosine":
        mu = X.mean(axis=0)
        sigma = X.std(axis=0)
        sigma[sigma == 0] = 1
        Z = (X - mu) / sigma
        # Cosine-Distanz
        normen = np.linalg.norm(Z, axis=1, keepdims=True)
        normen[normen == 0] = 1
        Z_norm = Z / normen
        distanz = 1 - Z_norm @ Z_norm.T
        distanz = np.clip(distanz, 0, 2)

    else:
        raise ValueError(f"Unbekannte Methode: {methode}. Wähle 'classic' oder 'cosine'.")

    return pd.DataFrame(distanz, index=labels, columns=labels)


# 4. Clusteranalyse

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def cluster_texte(
    delta_matrix: pd.DataFrame,
    methode: str = "ward",
) -> tuple[np.ndarray, list[str]]:

    labels = list(delta_matrix.index)
    dist_array = squareform(delta_matrix.values, checks=False)
    linkage_methode = methode if methode != "ward" else "ward"
    Z = linkage(dist_array, method=linkage_methode)
    return Z, labels


# 5. Zusammenfassende Statistiken

def zusammenfassung(df: pd.DataFrame, metadata: dict, top_n: int = 20) -> pd.DataFrame:
    """
    Gibt für jeden Text die top_n häufigsten Wörter und Grundstatistiken zurück.
    Nützlich für die Notebook-Exploration.
    """
    rows = []
    for text_id, row in df.iterrows():
        top_woerter = row.nlargest(top_n).to_dict()
        rows.append({
            "text_id": text_id,
            "label": metadata[text_id]["label"],
            "autor": metadata[text_id]["autor"],
            "top_woerter": json.dumps(top_woerter, ensure_ascii=False),
        })
    return pd.DataFrame(rows).set_index("text_id")


if __name__ == "__main__":
    df, meta = lade_korpus()
    delta = berechne_delta(df, methode="classic")
    print("\nDelta-Matrix (Classic):")
    print(delta.round(3))
    Z, labels = cluster_texte(delta)
    print(f"\nClustering abgeschlossen. {len(labels)} Texte geclustert.")
