"""
Modul zur videobasierten Gesichtserkennung.

Nutzt Mediapipe BlazeFace, um Positionen (BoundingBoxes) von Gesichtern in Videoframes zu ermitteln.
"""

import mediapipe as mp
import cv2
import logging
from typing import List, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class BoundingBox:
    """
    Repräsentiert eine rechteckige Box um ein erkanntes Gesicht im Bild.
    Die Box wird durch die Koordinaten der oberen linken Ecke sowie Breite und Höhe in Pixeln definiert.
    """
    x: int # Horizontale Position der oberen linken Ecke.
    y: int # Vertikale Position der oberen linken Ecke.
    w: int # Bereite des erkannten Bereichs.
    h: int # Höhe des erkannten Bereichs.

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        """
        Returns:
            Gibt (x1, y1, x2, y2) zurück für einfaches Ausschneiden.
        """
        return self.x, self.y, self.x + self.w, self.y + self.h


class FaceDetector:
    """
    Komponente zur Gesichtserkennung mit Mediapipe.
    Diese Klasse verarbeitet Videobilder und gibt eine Liste von Bounding-Boxen für alle im Bild
    gefunden Gesichter zurück. Das verwendete Modell ist Mediapipe-BlazeFace.
    Dieses Modell bietet zwei verschiedene Modi:
        Long Range: bis 5 Meter
        Short Range: Selfie, < Meter
    """
    def __init__(self, model_selection: int = 1, min_confidence: float = 0.5):
        """
        Initialisiert den MediaPipe Face Detection Detektor.

        Args:
            model_selection: Modus für die Reichweite. 0 für kurze Distanz (bis 2m), 1 für weite Distanz (bis 5m)
            min_confidence: Mindest-Konfidenz damit eine Erkennung als gültig gewertet wird.
        """

        # model_selection=1 ist das "Long Range" Modell (bis 5 Meter)
        # model_selection=0 ist für "Short Range" (Selfie, < 2 Meter)
        self.mp_face_detection = mp.solutions.face_detection
        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=model_selection,
            min_detection_confidence=min_confidence
        )
        logger.info(f"FaceDetector initialized (Mode: {'Long Range' if model_selection == 1 else 'Short Range'}).")

    def detect(self, frame) -> List[BoundingBox]:
        """
        Erkennt Gesichter in einem übergebenen Videobild.

        Das Bild wird intern von BGR (OpenCV-Standard) nach RGB konvertiert,
        bevor es durch das Mediapipe-Modell verarbeitet wird.
        Die relativen Koordinaten werden anschließend in absolute Pixelwerte umgerechnet.

        Args:
            frame: Das aktuelle Videobild im BGR-Format.

        Returns:
            Eine Liste von BoundingBox-Objekten, die die Positionen aller erkannten Gesichter beschreiben.
        """


        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(frame_rgb)

        boxes = []
        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box

                # Umrechnung von Relativ (0.0-1.0) in Pixel
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)

                # Sicherstellen, dass Box im Bild bleibt
                x = max(0, x)
                y = max(0, y)
                bw = min(bw, w - x)
                bh = min(bh, h - y)

                boxes.append(BoundingBox(x, y, bw, bh))

        return boxes