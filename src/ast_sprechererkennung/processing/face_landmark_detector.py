"""
Modul zur Erkennung von Gesichtspunkten / Landmarken.

Verwendet Mediapipe FaceMesh, um ein detailliertes Array (468) von 3D Gesichtspunkten eines Gesichts zu extrahieren.
Diese Punkte ermöglichen eine Analyse von Mimik und Mundbewegungen.
"""

import cv2
import logging
import mediapipe as mp
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class FaceMeshConfig:
    """
    Konfiguration für den FaceMesh-Detektor.
    """
    static_image_mode: bool = False
    max_num_faces: int = 5
    refine_landmarks: bool = True # Aktiviert zusätzliche Landmarks für Augen und Lippen
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

class FaceLandmarkDetector:
    """
    Diese Klasse verarbeitet einzelne ausgeschnittene Gesichter und liefert die zugehörigen 3D-Landmarken-Koordinaten
    zurück.
    """
    def __init__(self, settings: FaceMeshConfig):
        """
        Initialisiert den FaceMesh-Detektor mit den übergebenen Settings.

        Args:
            settings: Ein FaceMeshConfig-Objekt mit den gewünschten Parametern.
        """
        self.config = settings
        logger.info(f"Initializing FaceMesh (Max Faces: {settings.max_num_faces})...")

        self._mp_face_mesh = mp.solutions.face_mesh
        self.detector = self._mp_face_mesh.FaceMesh(
            static_image_mode=settings.static_image_mode,
            max_num_faces=settings.max_num_faces,
            refine_landmarks=settings.refine_landmarks,
            min_detection_confidence=settings.min_detection_confidence,
            min_tracking_confidence=settings.min_tracking_confidence
        )

    def process(self, frame):
        """
        Extrahiert die Landmarken aus dem übergebenen Bildsegment.
        Das Bild wird nach RGB konvertiert. Für bessere Performance wird der Speicherbereich während der
        Verarbeitung schreibgeschützt.

        Args:
            frame: Das Bildsegment (ausgeschnittenes Gesicht) im BGR-Format.

        Returns:
            Ein Objekt mit Landmarken-Daten (Mediapipe-Format) des ersten gefunden Gesichts
            oder None, falls keine Punkte erkannt wurden.
        """
        # Mediapipe benötigt RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frame_rgb.flags.writeable = False
        results = self.detector.process(frame_rgb)

        if not results.multi_face_landmarks:
            return None
        return results.multi_face_landmarks[0]

    def stop(self):
        """
        Gibt die vom Mediapipe-Modell belegten Ressourcen frei.
        """
        if hasattr(self, "detector") and self.detector:
            self.detector.close()
            self.detector = None
            logger.info("FaceMesh stopped.")