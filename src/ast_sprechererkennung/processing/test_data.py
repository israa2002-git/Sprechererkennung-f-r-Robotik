"""
Modul zum Sammeln, Verwalten und Exportieren zeitlicher Ereignisse.
Zuständig für das Tracking von Statusänderungen (z.B. "fängt an zu sprechen", "hört auf")
über die Zeit und das Serialisieren in JSON.
"""

import json
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class TestDataCollector:
    """
    Sammelt und aggregiert zeitliche Sprech-Ereignisse (Start- und Endzeiten) pro erkanntem Gesicht.

    Verfolgt den Sprech-Status über Frames hinweg und generiert zusammenhängende Zeitblöcke,
    sobald ein Sprecher aufhört zu sprechen oder aus dem Bild verschwindet.
    Das Ergebnis dient als Ground-Truth für Evaluierungen oder zum Speichern von Modell-Vorhersagen.
    """
    def __init__(self, output_path: str):
        """
        Initialisiert den State-Tracker für aktive Events.

        Args:
            output_path: Ziel-Dateipfad für den finalen JSON-Export.
        """
        self.output_path = output_path
        self.events = []
        self.active_events: Dict[int, float] = {}  # FaceID -> Start time (float sec)
        self.last_seen_speaking_ids = set()
        self.last_timestamp = 0.0

    def update(self, timestamp: float, face_id: int, is_speaking: bool):
        """
        Verarbeitet den Sprechstatus eines spezifischen Gesichts in diesem Frame.
        Startet ein neues Event, falls die Person zu sprechen beginnt.
        Schließt das laufende Event, falls die Person aufhört zu sprechen.

        Args:
            timestamp: Aktuelle Video-Zeit in Sekunden.
            face_id: Eindeutige ID der Person.
            is_speaking: True, wenn die Person im aktuellen Frame spricht.
        """
        self.last_timestamp = timestamp
        self.last_seen_speaking_ids.add(face_id)

        if is_speaking and face_id not in self.active_events:
            self.active_events[face_id] = timestamp

        elif not is_speaking and face_id in self.active_events:
            self._close_event(face_id, timestamp)

    def frame_done(self, timestamp: float, current_visible_ids: set):
        """
        Räumt Events von nicht mehr sichtbaren Gesichtern auf.

        Args:
            timestamp: Aktuelle Video-Zeit in Sekunden.
            current_visible_ids: Ein Set aller IDs, die im aktuellen Frame gefunden wurden.
        """
        self.last_timestamp = timestamp
        disappeared_ids = set(self.active_events.keys()) - current_visible_ids

        for face_id in disappeared_ids:
            self._close_event(face_id, timestamp)

    def _close_event(self, face_id: int, end_time: float):
        """
        Finalisiert ein Sprech-Event.

        Args:
            face_id: ID der Person.
            end_time: Endzeitpunkt des Sprechens in Sekunden.
        """
        start_time = self.active_events.pop(face_id)
        self.events.append({
            "face_id": int(face_id),
            "start_ms": int(start_time * 1000),
            "end_ms": int(end_time * 1000)
        })

    def flush_active_events(self):
        """
        Erzwingt das Schließen aller aktuell noch aktiven Events.
        Wird aufgerufen, wenn das Video/der Stream komplett endet.
        """
        for face_id in list(self.active_events.keys()):
            self._close_event(face_id, self.last_timestamp)

    def save(self):
        """
        Schließt offene Events und speichert die Historie in JSON.
        """
        if not self.output_path: return
        self.flush_active_events()
        data = {"prediction_events": self.events}
        try:
            with open(self.output_path, "w") as f:
                json.dump(data, f, indent=2)
            logger.info(f"Testdaten ({len(self.events)} Events) gespeichert: {self.output_path}")
        except IOError as e:
            logger.error(f"Fehler beim Speichern der Testdaten: {e}")