"""
Modul zum Tracken von Personen.

Dieses Modul ordnet Gesichter über aufeinanderfolgende Video-Frames hinweg eindeutigen IDs zu.
Dazu werden die Embeddings verglichen und mit einem zeitlichen Verlauf verwaltet.
"""

import time
import numpy as np
from collections import deque
from scipy.spatial.distance import cosine
import logging
from dataclasses import dataclass, field
from typing import Dict, List

logger = logging.getLogger(__name__)


@dataclass
class FaceIdentity:
    """
    Speichert Informationen über eine erkannte Person.
    """
    id: int # eindeutige ID
    embedding: np.ndarray # Aktuelles Embedding der Person
    last_seen: float # Letzte Sichtung
    history: deque = field(default_factory=lambda: deque(maxlen=5)) # Eine Liste der letzten Embeddings zur Mittelwertbildung.


class FaceTracker:
    """
    Verwaltet bekannte Identitäten und ordnet Gesichter (Embeddings) bestehenden IDs zu.

    Der Tracker nutzt die Ähnlichkeit zwischen dem neuen Embedding un dem historischen Durchschnitt einer Person,
    um eine Identifikation vorzunehmen.
    """

    def __init__(self, similarity_threshold: float = 0.4, id_expiry_seconds: float = 20.0):
        """
        Initialisiert den Tracker mit Schwellenwerten für Identifikation und Verfallszeit.

        Args:
            similarity_threshold: Maximale zulässige Kosinus-Distanz für eine Übereinstimmung.
            (Kleiner = Strenger)
            id_expiry_seconds: Zeitdauer in Sekunden, nach der eine ID gelöscht wird,
            wenn sie nicht mehr im Bild gesehen wurde.
        """
        self.threshold = similarity_threshold
        self.expiry = id_expiry_seconds

        self.next_id = 0
        self.known_faces: Dict[int, FaceIdentity] = {}

    def get_id(self, embedding: np.ndarray) -> int:
        """
        Ermittelt die ID für ein gegebenes Embedding oder erstellt eine neue.

        Vergleicht das neue Embedding mit dem Durchschnitt der Historie aller bekannten Gesichter mittels Kosinus-Distanz.
        Bei einer Übereinstimmung innerhalb des Schwellenwerts wird die bestehende ID zurückgegeben
        und deren Historie aktualisiert.

        Args:
            embedding: Das extrahierte Embedding des Gesichts.

        Returns:
            Die eindeutige ID der Person.
        """

        now = time.time()
        best_match_id = None
        min_dist = float('inf')

        for face_id, identity in self.known_faces.items():
            avg_hist_embedding = np.mean(identity.history, axis=0)

            dist = cosine(embedding, avg_hist_embedding)

            if dist < self.threshold and dist < min_dist:
                min_dist = dist
                best_match_id = face_id

        if best_match_id is not None:
            identity = self.known_faces[best_match_id]
            identity.embedding = embedding
            identity.last_seen = now
            identity.history.append(embedding)
            return best_match_id
        else:
            new_id = self.next_id
            self.next_id += 1

            new_identity = FaceIdentity(
                id=new_id,
                embedding=embedding,
                last_seen=now
            )
            new_identity.history.append(embedding)
            self.known_faces[new_id] = new_identity

            logger.info(f"New Person: ID {new_id}")
            return new_id

    def cleanup(self):
        """
        Entfernt veraltete Identitäten aus dem Speicher.
        Sucht nach IDs, deren letzte Sichtung länger als das konfigurierte Verfallsdatum zurückliegt und löscht diese.
        """
        now = time.time()

        expired_ids = [
            fid for fid, data in self.known_faces.items()
            if (now - data.last_seen) > self.expiry
        ]

        for fid in expired_ids:
            logger.info(f"ID {fid} expired (Timeout).")
            del self.known_faces[fid]