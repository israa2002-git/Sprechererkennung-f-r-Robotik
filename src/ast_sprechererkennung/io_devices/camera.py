"""
Modul für die Video-Erfassung und Bereitstellung.
Kapselt OpenCV-Zugriffe für Live-Kameras und Videodateien.
"""

from typing import Protocol, Tuple, Optional, runtime_checkable
from queue import Queue, Empty, Full
import cv2
import logging
import numpy as np
import threading
import time
import sys

logger = logging.getLogger(__name__)


@runtime_checkable
class VideoProvider(Protocol):
    """
    Schnittstelle für Video-Datenquellen.
    Abstrahiert die Herkunft der Video-Frames (Datei, Live-Kamera, Simulation),
    sodass die Verarbeitungspipeline unabhängig von der Quelle agieren kann.
    """
    def start(self) -> None:
        """Startet die Video-Erfassung (Öffnen der Hardware oder Start der Simulation)."""
        ...

    def stop(self) -> None:
        """Stoppt die Erfassung und gibt Hardware/File-Handles frei."""
        ...

    def read(self) -> Optional[Tuple[float, np.ndarray]]:
        """
        Ruft den nächsten/aktuellsten Video-Frame ab.
        Returns: Ein Tupel (Timestamp in Sekunden, Bild als Numpy-Array) oder None bei EOF/Fehler.
        """
        ...

    @property
    def fps(self) -> float: ...


class FileVideoProvider:
    """
    Liest Frames sequenziell aus einer Videodatei.
    Frames werden bei Bedarf direkt beim Einlesen auf eine Zielauflösung herunterskaliert.
    """
    def __init__(self, video_path: str, width: int = 1280, height: int = 720):
        """
        Öffnet den File-Stream und liest Metadaten (FPS, Frame-Anzahl) aus dem Header.

        Args:
            video_path: Pfad zur Videodatei.
            width: Ziel-Breite für das Resampling.
            height: Ziel-Höhe für das Resampling.
        """
        self.filepath = video_path
        self.target_size = (width, height)

        logger.info(f"Initializing camera in File mode for: {video_path}")
        self.cap = cv2.VideoCapture(self.filepath)
        if not self.cap.isOpened():
            raise IOError(f"Opening Video failed: {self.filepath}")

        self._fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self._fps <= 0:
            self._fps = 30.0
            logger.warning("Could not get video FPS. Defaulting to 30 FPS.")

        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_seconds = self.frame_count / self._fps if self._fps else 0

    @property
    def fps(self) -> float:
        """
        Gibt die aus den Video-Metadaten gelesene Framerate zurück.

        Returns:
            float: Bilder pro Sekunde.
        """
        return self._fps

    def start(self):
        """Die Datei wurde bereits im Konstruktor geöffnet."""
        pass

    def stop(self):
        """Gibt Ressourcen frei."""
        if self.cap.isOpened():
            self.cap.release()
        logger.info("Video-File closed.")

    def read(self) -> Optional[Tuple[float, np.ndarray]]:
        """
        Liest den nächsten Frame.
        Skaliert das Bild per cv2.resize auf die Zielauflösung herunter.

        Returns:
            Ein Tupel (Timestamp in Sekunden, Bild als Numpy-Array) oder None bei EOF/Fehler.
        """
        if not self.cap.isOpened():
            return None

        success, frame = self.cap.read()

        if not success or frame is None:
            return None

        # Resize if necessary
        h, w = frame.shape[:2]
        if h > self.target_size[1] or w > self.target_size[0]:
            scale = min(self.target_size[0] / w, self.target_size[1] / h)
            new_w, new_h = int(w * scale), int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h))

        timestamp = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        return timestamp, frame


class LiveVideoProvider:
    """
    Erfasst Videoframes in Echtzeit von einer Webcam.
    Lagert das Lesen der Kamera in einen separaten Thread aus.
    """
    def __init__(self, device_index: int = 0, width: int = 640, height: int = 480, fps: float = 30.0):
        """
        Initialisiert das Threading-Setup und die Queue.

        Args:
            device_index: Hardware-Index der Kamera (0 ist meist die Default-Webcam).
            width: Gewünschte Bildbreite.
            height: Gewünschte Bildhöhe.
            fps: Gewünschte Bilder pro Sekunde.
        """
        self.device_index = device_index
        self.resolution = (width, height)
        self.cap = None
        self._fps = fps

        # Threading
        self.running = threading.Event()
        self.thread = threading.Thread(target=self._reader_thread, daemon=True)

        # Queue - in the live environment we only need the newest frame
        self.queue = Queue(maxsize=1)

    @property
    def fps(self) -> float:
        """
        Gibt die Framerate zurück (versucht Hardware-Feedback zu nutzen, sonst Fallback).

        Returns:
            float: Bilder pro Sekunde.
        """
        return self._fps

    def _open_camera(self):
        """
        Iteriert über plattformspezifische Kamera-Backends (DSHOW, V4L2, AVFOUNDATION),
        um die Verbindung zur Hardware herzustellen. Konfiguriert die Zielauflösung.
        """
        if sys.platform == "win32":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        elif sys.platform == "linux":
            backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
        elif sys.platform == "darwin":
            backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(self.device_index, backend)
            if cap.isOpened():
                # set Settings if needed
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

            success, _ = cap.read()
            if success:
                self.cap = cap
                actual_fps = cap.get(cv2.CAP_PROP_FPS)
                if actual_fps > 0: self._fps = actual_fps
                logger.info(f"Camera opened with Backend: {backend}, FPS:{self._fps}")
                return
            cap.release()
        raise IOError("Camera not found.")

    def start(self):
        """Öffnet die Kamera und startet den Lese-Thread."""
        if self.running.is_set(): return
        self._open_camera()
        self.running.set()
        self.thread.start()
        logger.info("Live-Video started.")

    def stop(self):
        """Beendet den Lese-Thread sicher und gibt das Hardware-Device frei."""
        self.running.clear()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
        logger.info("Live-Video stopped.")

    def _reader_thread(self):
        """
        Hintergrund-Thread: Blockiert auf `cap.read()`.
        Wirft alte Frames aggressiv aus der Queue (maxsize=1) und pusht den neuesten,
        um sicherzustellen, dass die Pipeline niemals in der Vergangenheit ist.
        """
        while self.running.is_set() and self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                logger.warning("Video Frame error.")
                time.sleep(0.1)
                continue

            timestamp = time.time()

            # clear queue
            try:
                self.queue.get_nowait()
            except Empty:
                pass

            self.queue.put((timestamp, frame))
        logger.info("Reader thread stopped.")

    def read(self) -> Optional[Tuple[float, np.ndarray]]:
        """
        Holt den jüngsten Frame aus der synchronisierten Queue.
        Blockiert maximal 3 Sekunden, falls die Kamera kurzzeitig keine Daten liefert.

        Returns:
            Ein Tupel (Timestamp in Sekunden, Bild als Numpy-Array) oder None bei EOF/Fehler/Timeout.
        """
        try:
            return self.queue.get(timeout=3.0)
        except Empty:
            logger.warning("Video timeout.")
            return None


class SimulatedLiveVideoProvider:
    """
    Simuliert einen Live-Stream aus einer vorhandenen Videodatei.
    Skipped Frames, wenn Pipeline langsamer läuft als die reale Zeit.
    """
    def __init__(self, video_path: str, width: int = 1280, height: int = 720):
        """
        Bereitet die Datei-Simulation vor. Nutzt intern eine begrenzte Queue und Threading,
        um das zeitliche Verhalten einer echten Hardware-Kamera zu imitieren.

        Args:
            video_path: Pfad zur Quell-Videodatei.
            width: Ziel-Breite für das Resampling.
            height: Ziel-Höhe für das Resampling.
        """
        self.cap = cv2.VideoCapture(video_path)
        self.target_size = (width, height)
        self._fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.queue = Queue(maxsize=1)  # Drop old frames
        self.running = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)

    @property
    def fps(self) -> float:
        """
        Gibt die aus den Video-Metadaten gelesene Framerate zurück.

        Returns:
            float: Bilder pro Sekunde.
        """
        return self._fps

    def start(self):
        """Startet den Simulations-Thread."""
        self.running.set()
        self.thread.start()

    def stop(self):
        """Beendet den Thread und schließt die Videodatei."""
        self.running.clear()
        self.thread.join()
        self.cap.release()

    def _worker(self):
        start_wall_time = time.time()
        start_video_time = 0.0

        if self.cap.isOpened():
            start_video_time = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        while self.running.is_set() and self.cap.isOpened():
            current_video_pos = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            video_elapsed = current_video_pos - start_video_time
            wall_elapsed = time.time() - start_wall_time

            wait_time = video_elapsed - wall_elapsed
            if wait_time > 0:
                time.sleep(wait_time)

            success, frame = self.cap.read()
            if not success: break  # End of video

            # Resize if necessary
            h, w = frame.shape[:2]
            if h > self.target_size[1] or w > self.target_size[0]:
                scale = min(self.target_size[0] / w, self.target_size[1] / h)
                new_w, new_h = int(w * scale), int(h * scale)
                frame = cv2.resize(frame, (new_w, new_h))

            timestamp = current_video_pos

            # clear queue
            try:
                self.queue.get_nowait()
            except Empty:
                pass

            self.queue.put((timestamp, frame))

    def read(self):
        """
        Holt den freigegebenen Frame aus der Simulations-Queue.

        Returns:
            Ein Tupel (Timestamp in Sekunden, Bild als Numpy-Array) oder None bei EOF.
        """
        try:
            return self.queue.get(timeout=3.0)
        except Empty:
            return None