"""
Modul zur präzisen Leistungsmessung (Profiling) der Pipeline.
Ermöglicht das Messen der Ausführungszeit einzelner Komponenten pro Frame,
ohne massiven Overhead zu erzeugen. Nutzt `time.perf_counter()` für Zeitstempel.
"""

import time
import json
import logging
from collections import defaultdict
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

class Benchmark:
    """
    Datensammler für Pipeline-Metriken.
    Speichert Metadaten (Hardware, Settings) und aggregiert Zeiten pro Frame.
    Alle Daten werden im RAM gehalten und erst am Ende der Pipeline auf die Festplatte serialisiert.
    """
    def __init__(self, output_path: Optional[str] = None):
        """
        Initialisiert den Benchmark-Tracker. Wenn kein Pfad übergeben wird, bleibt der Tracker inaktiv.
        """
        self.output_path = output_path
        self.active = output_path is not None
        
        # Block A: Metadata
        self.metadata: Dict[str, Any] = {
            "execution_date": datetime.now().isoformat()
        }
        
        # Block B: Global Metrics
        self.global_metrics: Dict[str, Any] = {}
        self._pipeline_start_time: float = 0.0
        
        # Block C: Frame Data
        self.frames: List[Dict[str, Any]] = []

        self._current_frame: Dict[str, Any] = {}
        self._current_components: Dict[str, List[float]] = defaultdict(list)
        self._starts: Dict[str, float] = {}

    def set_metadata(self, key: str, value: Any):
        """
        Hinterlegt allgemeine Metadaten (z.B. genutzte Hardware).

        Args:
            key: Name der Eigenschaft (z.B. "hardware_mode").
            value: Beliebiger serialisierbarer Wert.
        """
        if self.active:
            self.metadata[key] = value

    def set_global_metric(self, key: str, value: Any):
        """
        Speichert globale, nicht frame-spezifische Messwerte.

        Args:
            key: Name der Metrik (z.B. "total_processing_time").
            value: Der gemessene Wert.
        """
        if self.active:
            self.global_metrics[key] = value

    def start_pipeline(self):
        """Setzt den initialen Zeitstempel für die gesamte Pipeline."""
        if self.active:
            self._pipeline_start_time = time.time()

    def stop_pipeline(self, frame_count: int, video_fps: float = 30.0):
        """
        Finalisiert die Messung der Pipeline. Berechnet globale Metriken
        wie die durchschnittliche Framerate (FPS) und den Real-Time-Factor (RTF).

        Args:
            frame_count: Gesamtzahl der verarbeiteten Frames.
            video_fps: Framerate des Ursprungsvideos zur Berechnung des Real-Time-Factors.
        """
        if not self.active or self._pipeline_start_time == 0.0:
            return
            
        total_time_s = time.time() - self._pipeline_start_time
        video_duration_s = frame_count / video_fps if video_fps > 0 else 0
        
        self.global_metrics["total_processing_time_s"] = total_time_s
        self.global_metrics["video_duration_s"] = video_duration_s
        self.global_metrics["total_frames_processed"] = frame_count
        
        if total_time_s > 0:
            self.global_metrics["average_pipeline_fps"] = frame_count / total_time_s
            
        if video_duration_s > 0:
            self.global_metrics["real_time_factor"] = total_time_s / video_duration_s

    def start_frame(self, frame_index: int):
        """
        Initialisiert die Speicherstrukturen für einen neuen Frame und
        startet die Messung der Gesamt-Frame-Zeit.

        Args:
            frame_index: Fortlaufende absolute Nummer des aktuellen Frames.
        """
        if not self.active:
            return
        self._current_frame = {
            "frame_index": frame_index,
            "num_faces_detected": 0  # Will be updated
        }
        self._current_components.clear()
        self._starts.clear()
        self.start("pipeline_total")

    def end_frame(self, num_faces_detected: int = 0):
        """
        Beendet die Gesamt-Frame-Messung, extrahiert die Pipeline- und I/O-Zeiten
        und speichert das Frame-Ergebnis in der internen Liste.

        Args:
            num_faces_detected: Anzahl der in diesem Frame verarbeiteten Gesichter.
        """
        if not self.active or not self._current_frame:
            return
            
        self.stop("pipeline_total")

        pipeline_total = self._current_components.pop("pipeline_total", [0.0])[0]
        io_read = self._current_components.pop("io_read", [0.0])[0] if "io_read" in self._current_components else 0.0
        
        self._current_frame["num_faces_detected"] = num_faces_detected
        self._current_frame["pipeline_total_ms"] = pipeline_total
        self._current_frame["io_read_ms"] = io_read
        self._current_frame["components"] = dict(self._current_components)
        
        self.frames.append(self._current_frame)
        self._current_frame = {}

    def start(self, name: str):
        """
        Startet eine benannte Stoppuhr

        Args:
            name: Eindeutiger Identifikator für den Code-Block (z.B. "FaceDetector").
        """
        if not self.active:
            return
        self._starts[name] = time.perf_counter()

    def stop(self, name: str):
        """
        Stoppt eine benannte Stoppuhr.

        Args:
            name: Eindeutiger Identifikator, der bei `start()` verwendet wurde.
        """
        if not self.active or name not in self._starts:
            return
        
        duration_ms = (time.perf_counter() - self._starts.pop(name)) * 1000.0
        self._current_components[name].append(duration_ms)

    def measure(self, name: str):
        return BenchmarkContext(self, name)

    def save(self):
        """
        Serialisiert den gesamten gesammelten Zustand als strukturierte JSON-Datei
        und schreibt sie auf die Festplatte.
        """
        if not self.active:
            return

        output_data = {
            "metadata": self.metadata,
            "global_metrics": self.global_metrics,
            "frames": self.frames
        }

        try:
            path = Path(self.output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=4)
            logger.info(f"Benchmark data saved to: {self.output_path}")
        except Exception as e:
            logger.error(f"Failed to save benchmark data: {e}")

class BenchmarkContext:
    """
    Hilfsklasse, die das Context-Manager-Protokoll für
    die Methode der Benchmark-Klasse implementiert.
    """
    def __init__(self, benchmark: Benchmark, name: str):
        """Verknüpft den Context mit der zentralen Benchmark-Instanz und dem Mess-Namen."""
        self.benchmark = benchmark
        self.name = name

    def __enter__(self):
        """Wird beim Betreten des `with`-Blocks aufgerufen. Startet die Zeitmessung."""
        self.benchmark.start(self.name)

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Wird beim Verlassen des `with`-Blocks aufgerufen. Stoppt die Zeitmessung."""
        self.benchmark.stop(self.name)
