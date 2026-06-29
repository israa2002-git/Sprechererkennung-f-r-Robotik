"""
Hilfsfunktionen zur Analyse von Gesichtspunkten.

Dieses Modul beinhaltet Werkzeuge zur Umrechnung von lokalen Koordinaten in globale Bildkoordinaten
sowie zur Berechnung von normalisierten Werten für die Mundöffnung und Lippenbewegung.
"""

import math
from typing import NamedTuple

from dataclasses import dataclass


@dataclass
class Point:
    """
    Ein einfacher 3D-Punkt im Bildraum.
    """
    x: float # Horizontale Koordinate in Pixeln
    y: float # Vertikale Koordinate in Pixeln
    z: float = 0.0 # Tiefe des Punktes (relativ zur Gesichtsgröße)


@dataclass
class GlobalLandmarks:
    """
    Container für eine Liste von 3D-Punkten in globalen Bildkoordinaten.
    """
    landmark: list[Point]


def map_landmarks_to_global(local_landmarks, bounding_box) -> GlobalLandmarks:
    """
    Transformierte relative Landmarken eines ausgeschnittenen Gesichts in globale Pixel-Koordinaten.
    Berechnet basierend auf der Position und Größe der Bounding-Box die Position des Gesichtspunktes im ursprünglichen Bild.

    Args:
        local_landmarks: Die von MediaPipe gelieferten relativen Landmarken (0.0 bis 1.0)
        bounding_box: Die Bounding-Box des Gesichts im Bild.

    Returns:
        Ein GlobalLandmarks-Objekt mit den absolut berechneten Koordinaten.
    """
    global_points = []
    bx, by, bw, bh = bounding_box.x, bounding_box.y, bounding_box.w, bounding_box.h
    for lm in local_landmarks.landmark:
        px = bx + (lm.x * bw)
        py = by + (lm.y * bh)
        pz = lm.z * bw
        global_points.append(Point(x=px, y=py, z=pz))

    return GlobalLandmarks(landmark=global_points)


class FaceIndices(NamedTuple):
    """
    Zuordnung von MediaPipe-Landmark-Indizes zu Variablen. Vermeidet Magic-Numbers.
    """
    LIP_TOP_CENTER: int = 13
    LIP_BOTTOM_CENTER: int = 14
    LIP_TOP_LEFT: int = 81
    LIP_BOTTOM_LEFT: int = 178
    LIP_TOP_RIGHT: int = 311
    LIP_BOTTOM_RIGHT: int = 402
    LIP_OUTER_TOP: int = 0
    LIP_OUTER_BOTTOM: int = 17

    EYE_LEFT_OUTER: int = 33
    EYE_RIGHT_OUTER: int = 263


INDICES = FaceIndices()


def euclidean_distance_pixel(p1, p2) -> float:
    """
    Berechnet den euklidischen Abstand zwischen zwei Punkten in Pixeln.

    Args:
        p1: Der erste Punkt.
        p2: Der zweite Punkt.

    Returns:
        Der Abstand als Float.
    """
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def calculate_normalized_mouth_opening(landmarks_global: GlobalLandmarks, min_dist_threshold: float = 1.0) -> float:
    """
    Berechnet die Mundöffnung normalisiert zur Kopfgröße.

    Um Unabhängigkeit von der Entfernung der Person zur Kamera zu erreichen wird der vertikale Abstand
    zwischen den Lippen durch den horizontalen Abstand zwischen den Augen geteilt.

    Args:
        landmarks_global: Landmarken in globalen Pixelkoordinaten.
        min_dist_threshold: Mindestabstand der Augen, um Div/0 zu vermeiden.

    Returns:
        Verhältnis der Mundöffnung.
    """

    lm = landmarks_global.landmark

    h_center = euclidean_distance_pixel(lm[INDICES.LIP_TOP_CENTER], lm[INDICES.LIP_BOTTOM_CENTER])
    h_left = euclidean_distance_pixel(lm[INDICES.LIP_TOP_LEFT], lm[INDICES.LIP_BOTTOM_LEFT])
    h_right = euclidean_distance_pixel(lm[INDICES.LIP_TOP_RIGHT], lm[INDICES.LIP_BOTTOM_RIGHT])

    avg_opening = (h_center + h_left + h_right) / 3.0

    eye_dist = euclidean_distance_pixel(lm[INDICES.EYE_LEFT_OUTER], lm[INDICES.EYE_RIGHT_OUTER])

    if eye_dist < min_dist_threshold:
        return 0.0

    return avg_opening / eye_dist


def calculate_inner_outer_lip_ratio(landmarks_global: GlobalLandmarks) -> float:
    """
    Berechnet das Verhältnis der inneren Mundöffnung zur gesamten Lippenhöhe.
    Dies hilft dabei Sprechbewegungen von reinem Mundöffnen (z.B. Gähnen) zu unterscheiden,
    indem die Lippenform betrachtet wird.
    Args:
        landmarks_global: Die Landmarken in globalen Pixelkoordinaten.

    Returns:
        Ein Verhältnis zwischen 0.0 bis 1.0.
    """

    lm = landmarks_global.landmark
    inner_h = euclidean_distance_pixel(lm[INDICES.LIP_TOP_CENTER], lm[INDICES.LIP_BOTTOM_CENTER])
    outer_h = euclidean_distance_pixel(lm[INDICES.LIP_OUTER_TOP], lm[INDICES.LIP_OUTER_BOTTOM])

    if outer_h < 1e-6:
        return 0.0

    return inner_h / outer_h
