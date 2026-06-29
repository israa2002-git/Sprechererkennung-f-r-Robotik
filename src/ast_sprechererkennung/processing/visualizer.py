"""
Modul für das Rendering von Debugging-Informationen.
Nutzt OpenCV-Zeichenfunktionen, um Bounding Boxes, Metriken und Landmarks direkt
auf bestehende Video-Frames zu zeichnen.
"""

import cv2
import logging
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
from ast_sprechererkennung.processing.geometry import GlobalLandmarks, Point

logger = logging.getLogger(__name__)

@dataclass
class VisualizerConfig:
    """
    Reines Datenobjekt zur Konfiguration der visuellen Darstellung.
    Enthält Konstanten wie Farben (BGR), Schriftarten und Abmessungen.
    """
    # Farben (BGR)
    color_speaking: Tuple[int, int, int] = (0, 255, 0)  # Green
    color_idle: Tuple[int, int, int] = (0, 0, 255)  # Red
    color_text: Tuple[int, int, int] = (255, 255, 255)  # White
    color_landmarks: Tuple[int, int, int] = (255, 255, 0)  # Cyan

    # Layout
    font_face: int = cv2.FONT_HERSHEY_SIMPLEX
    font_scale: float = 0.6
    thickness: int = 2
    padding: int = 10  # bounding box


@dataclass
class VisualizationData:
    """
    Datencontainer für alle relevanten Darstellungsinformationen eines Gesichts in einem Frame.
    """
    face_id: int
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    is_speaking: bool
    confidence: float
    landmarks: Optional[GlobalLandmarks] = None  # Optional -> debug=True


class Visualizer:
    """
    Verantwortlich für das Zeichnen von Overlays (Bounding Boxes, IDs, Status, Landmarks)
    auf den aktuellen Video-Frame.
    """
    def __init__(self, config: VisualizerConfig = VisualizerConfig()):
        """
        Initialisiert den Renderer mit einem Konfigurationsobjekt.
        """
        self.config = config
        self.window_name = "Speaker Identification"

    def draw_scene(self, frame, faces: List[VisualizationData]):
        """
        Haupt-Einstiegspunkt für das Rendering.
        Iteriert über alle erkannten Gesichter und wendet die Zeichenoperationen an.

        Args:
            frame: Das Numpy-Bildarray (wird in-place mutiert).
            faces: Liste mit den State-Daten (Bounding Box, Status, etc.) aller Personen.
        Returns: Das modifizierte Frame.
        """
        for face in faces:
            self._draw_single_face(frame, face)

        # Optional: draw an overlay for mode or fps?
        # self._draw_overlay(frame)
        return frame

    def _draw_single_face(self, frame, data: VisualizationData):
        """
        Zeichnet die visuellen Elemente für ein einzelnes Gesicht:
        Eine Status-farbkodierte Bounding Box, ein Text-Label (ID & Konfidenz) mit Outline
        zur besseren Lesbarkeit und die rohen Gesichts-Landmarks (Debugging).

        Args:
            frame: Das Bild-Array, das in-place mutiert wird.
            data: Das Container-Objekt mit Zustand und BoundingBox der Person.
        """
        x, y, w, h = data.bbox

        color = self.config.color_speaking if data.is_speaking else self.config.color_idle
        
        pad = self.config.padding
        # Draw bounding box
        cv2.rectangle(frame, (x - pad, y - pad), (x + w + pad, y + h + pad), color, self.config.thickness)

        label = f"ID{data.face_id} {data.confidence:.2f}"

        pos = (x - pad, y - pad - 10)
        cv2.putText(frame, label, pos, self.config.font_face, self.config.font_scale, (0, 0, 0), 3, cv2.LINE_AA) # Outline
        cv2.putText(frame, label, pos, self.config.font_face, self.config.font_scale, self.config.color_text, 1, cv2.LINE_AA) # Text

        # Optional, draw landmarks zeichnen for debugging
        if data.landmarks:
            for point in data.landmarks.landmark:
                cv2.circle(frame, (int(point.x), int(point.y)), 1, self.config.color_landmarks, -1)

    def show(self, frame):
        """
        Zeigt den modifizierten Frame in einem OpenCV Desktop-Fenster an.

        Args:
            frame: Das anzuzeigende Bild-Array.
        """
        cv2.imshow(self.window_name, frame)

    def stop(self):
        """Räumt auf und zerstört alle durch OpenCV erstellten GUI-Fenster."""
        cv2.destroyAllWindows()