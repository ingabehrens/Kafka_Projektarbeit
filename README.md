# Kafka Stilometrie – Projektstruktur

### Verzeichnisstruktur

```
kafka_stilometrie/
├── analyse.ipynb           Hauptnotebook
├── stilometrie.py          Burrows' Delta, Preprocessing, Clustering
├── visualisierung.py       Alle Plots
├── corpus/
│   ├── kafka/              Kafka-Texte
│   └── llm/                LLM-Texte
└── output/                 Generierte Ergebnisse (Plots, CSVs)
```

## Projekt Ausführen

Um die Ergebnisse zu reproduzieren müssen lediglich wenn nötig die benutzten Pakete installiert werden und dann das Notebook ausgeführt werden.

### Setup

```bash
pip install -r requirements.txt
```



### Notebook ausführen

```bash
jupyter notebook analyse.ipynb
```
oder im Notebook selbst einfach alle Zellen ausführen
