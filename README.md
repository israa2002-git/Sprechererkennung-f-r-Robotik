# AST-Sprechererkennung

> Studentisches Projekt

Ein Prototyp zur Sprecher-Identifikation in Video-Feeds. 
Das System erkennt Gesichter in einem Live-Kamerabild oder einer Videodatei, weist ihnen eine eindeutige ID zu 
und analysiert die Mundbewegung. 

## Voraussetzungen
- **Python:** Version 3.12 (MediaPipe ist aktuell nicht für 3.13 verfügbar)
- **FFmpeg:** Muss auf dem System installiert und in der `PATH`-Umgebungsvariable verfügbar sein (Wird für die Extraktion von Audiospuren aus Videodateien benötigt).

## Genutzte externe Software-Pakete
Das Projekt stützt sich auf folgende Hauptbibliotheken (Details in `requirements.txt`):
- **MediaPipe:** Gesichtserkennung (BlazeFace) und Landmark-Extraktion (FaceMesh).
- **PyTorch & facenet-pytorch:** Initiale Face-Embeddings (InceptionResnetV1).
- **ONNX Runtime:** Performante Alternative für Face-Embeddings (ArcFace).
- **OpenCV (cv2):** Videoverarbeitung und Visualisierung/Rendering.
- **Silero VAD:** Optionales Modell zur Spracherkennung (Voice Activity Detection).
- **NumPy & SciPy:** Mathematische Operationen und Kosinus-Distanzberechnung.

## Installation & Setup
1. Repository klonen
2. Virtuelle Umgebung mit Python 3.12 erstellen
3. Umgebung aktivieren: `.\.venv\Scripts\activate` (Windows)
4. Abhängigkeiten installieren: `pip install -r requirements.txt`
5. Projekt installieren: `pip install -e .`

**Optional ONNX (Für bessere Performance):**
Für die Verwendung von ONNX wird zusätzlich onnx und onnxruntime benötigt.
Die Runtime gibt es in verschiedenen Versionen, basierend auf dem Gerät das verwendet werden soll.
- `pip install onnx` # Immer notwendig, sowie eine der runtimes
- `pip install onnxruntime` # CPU
- `pip install onnxruntime-directml` # Windows AMD
- `pip install onnxruntime-gpu` # Windows / Linux Nvidia
- `pip install onnxruntime-rocm` # Linux AMD

## ONNX Modelle
Die ONNX-Dateien wurden aus den jeweiligen Python-Libraries exportiert:
```
facenet.onnx = facenet_pytorch InceptionResnetV1
arcface_r50.onnx = insightface buffalo_l/w600k_r50.onnx
arcface_mobile.onnx = insightface buffalo_s/w600k_mbf.onnx
```

Die ONNX-Modelle haben auf unseren Geräten größtenteils eine bessere Performance als facenet_pytorch. 
Den größten Unterschied haben wir auf einem Rechner mit einer AMD 7900XT GPU verzeichnet. 
Die ONNX DirectML Runtime ist deutlich schneller als pytorch-directml. 

## Architektur & Details
Die Pipeline ist modular und streng entkoppelt aufgebaut, sodass I/O-Prozesse und analytische Komponenten flexibel
ausgetauscht werden können. Ein zentraler Performance-Faktor ist die Nutzung von ONNX-basierten Modellen (wie ArcFace), 
die im Vergleich zur PyTorch-Implementierung (FaceNet) eine höhere Verarbeitungsgeschwindigkeit bieten. Das System operiert rein auf visueller Basis (Analyse von Lippenbewegungen). 

Die Hauptkomponenten unseres Systems sind:
- Face Detection => Bounding Boxes
- Face Encoding => Face Embedding	
- Face Tracker => ID-Zuweisung der Bounding Boxen 	
- Face Landmark Detector => Landmarks (Mediapipe Gesichtspunkte)
- Speech Analyzer

## Benutzung

Die Anwendung wird als Modul aus dem Hauptverzeichnis gestartet. 
Standardmäßig startet das Programm Headless.

### Kommandozeilen-Parameter

| Parameter       | Kurz  |   Typ   | Beschreibung                                                                           |
|:----------------|:-----:|:-------:|:---------------------------------------------------------------------------------------|
| `--file`        | `-f`  | `Pfad`  | Lädt eine Videodatei anstelle des Live-Kamera-Feeds.                                   |
| `--debug`       | `-d`  | `Flag`  | Aktiviert zusätzliches Logging und zeichnet Landmarks im Visualizer.                   |
| `--visualizer`  | `-v`  | `Flag`  | Aktiviert die visuelle Ausgabe (GUI-Fenster) der Pipeline.                             |
| `--test-output` | `-t`  | `Pfad`  | Speichert die Sprach-Aktivitäten (Events) als JSON für Evaluationen.                   |
| `--simulation`  | `-s`  | `Flag`  | Simuliert einen Live-Stream aus einer Datei (verwirft Frames, falls nötig).            |
| `--no-gpu`      | `-ng` | `Flag`  | Deaktiviert GPU-Features (CUDA/DirectML) und erzwingt reine CPU-Berechnung.            |
| `--benchmark`   | `-b`  | `Pfad`  | Aktiviert Profiling und speichert Laufzeit-Benchmarks als JSON ab.                     |
| `--onnx`        | `-o`  | `Pfad`  | Nutzt das ONNX-Backend. Ohne expliziten Pfad wird `models/facenet.onnx` geladen.       |
| `--threshold`   |       | `Float` | Ähnlichkeits-Schwellenwert für das Face-Tracking (kleiner = strenger). Standard: `0.4` |
| `--threads`     |       |  `Int`  | Begrenzt die Anzahl der CPU-Threads für die ONNX-Runtime. Experimentell!               |

### Beispiele

**Live-Analyse (Headless)**
```bash
ast-projekt
```
Alternativ:
```bash
python -m ast_sprechererkennung.main
```

**Mit Visualisierung (GUI)**
```bash
ast-projekt -v 
```

**File-Analyse (Video mit GUI)**
```bash
ast-projekt -v -f path/to/video
```

**ONNX mit Facenet Model und Visualisierung**
```bash
ast-projekt -o -v
```

**ONNX mit Arcface Model und Visualisierung**
```bash
ast-projekt -o models/arcface_mobile.onnx -v
```

## Autoren

Christian Kraft  
Bayan Hamido  
Israa Zammar  
Raphael Bieniek

## Changelog
- [x] **Mathematik-Refaktor:** Umstellung auf LLR (Log-Likelihood Ratio) und Sigmoid-Normalisierung.
- [x] **Hysterese:** Implementierung von Hysterese (Threshold On/Off) für stabilere Status-Wechsel.
- [x] **Modularisierung:** Saubere Trennung in `io_devices`, `processing` und `utility`.
- [x] **Graceful Shutdown:** SIGINT-Handling für sauberes Beenden im Headless-Modus.