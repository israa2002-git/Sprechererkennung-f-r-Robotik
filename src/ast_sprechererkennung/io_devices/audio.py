"""
Modul für die Audio-Erfassung und -Pufferung.
Bietet Abstraktionen für blockierungsfreie Echtzeit-Audioeingabe via Ringpuffer
sowie dateibasierte Extraktion mittels FFmpeg.
"""

import logging
import threading
import subprocess
import wave
import os
import numpy as np
import pyaudio
from typing import Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class AudioProvider(Protocol):
    """
    Schnittstelle für Audio-Datenquellen.
    Definiert den Vertrag zum Starten, Stoppen und Abrufen von Audiofenstern,
    unabhängig davon, ob die Daten live vom Mikrofon oder aus einer Datei stammen.
    """
    def start(self) -> None:
        """
        Startet die Audio-Erfassung (Hardware oder File-Stream).
        """
        ...

    def stop(self) -> None:
        """
        Beendet die Erfassung und gibt gebundene Ressourcen frei.
        """
        ...

    def get_window(self, timestamp: float, duration: float) -> np.ndarray:
        """
        Ruft ein spezifisches Audiofenster für einen Zeitpunkt ab.
        Args:
            timestamp: Ziel-Zeitpunkt in Sekunden.
            duration: Länge des gewünschten Fensters in Sekunden.
        Returns: Numpy-Array mit Audio-Samples (Float32).
        """
        ...

    @property
    def rate(self) -> int:
        """
        Gibt die konfigurierte Abtastrate (Sample Rate) in Hz zurück.
        """
        ...


class AudioRingBuffer:
    """
    Thread-sicherer Ringpuffer für kontinuierliche Audio-Datenströme.
    """
    def __init__(self, capacity_seconds: int, rate: int):
        """
        Initialisiert einen Speicherblock (Numpy-Array) für den Ringbuffer

        Args:
            capacity_seconds: Maximale Historie in Sekunden, die im Speicher gehalten wird.
            rate: Abtastrate (Sample Rate) in Hz.
        """
        self.rate = rate
        self.capacity_samples = int(capacity_seconds * rate)
        self.buffer = np.zeros(self.capacity_samples, dtype=np.float32)
        self.write_index = 0
        self.lock = threading.Lock()
        self.total_samples_written = 0

    def write(self, data: np.ndarray):
        """
        Kopiert neue Audio-Samples in den Ringpuffer.
        Thread-sicher gelockt, um Race-Conditions beim synchronen Lesen zu verhindern.

        Args:
            data: Eindimensionales Numpy-Array (Float32) mit den Audio-Samples.
        """
        n = len(data)
        with self.lock:
            end_index = self.write_index + n

            if end_index <= self.capacity_samples:
                self.buffer[self.write_index:end_index] = data
            else:
                first_part = self.capacity_samples - self.write_index
                self.buffer[self.write_index:] = data[:first_part]
                self.buffer[:n - first_part] = data[first_part:]

            self.write_index = (self.write_index + n) % self.capacity_samples
            self.total_samples_written += n

    def get_last(self, duration_seconds: float) -> np.ndarray:
        """
        Liest die jüngste Historie aus dem Puffer.
        Padded automatisch mit Nullen am Anfang, falls noch nicht genug Daten
        für die angeforderte Dauer erfasst wurden.

        Args:
            duration_seconds: Gewünschte Länge des Audiofensters in die Vergangenheit.

        Returns:
            Numpy-Array (Float32) der angeforderten Länge.
        """
        num_samples = int(duration_seconds * self.rate)

        with self.lock:
            if num_samples > self.total_samples_written:
                # not enough data present, fill with zeros
                out = np.zeros(num_samples, dtype=np.float32)
                valid_data = self._read_internal(self.total_samples_written)
                out[-len(valid_data):] = valid_data
                return out

            return self._read_internal(num_samples)

    def _read_internal(self, num_samples):
        """
        Interne Lese-Logik. Kopiert den zusammenhängenden Speicherblock
        oder fügt zwei Blöcke zusammen, falls der Lesebereich
        über das physische Ende des Ringpuffers hinausgeht.

        Args:
            num_samples: Exakte Anzahl der zu lesenden Samples.

        Returns:
            Zusammenhängendes Numpy-Array der Daten.
        """
        start_index = (self.write_index - num_samples) % self.capacity_samples

        if start_index + num_samples <= self.capacity_samples:
            return self.buffer[start_index: start_index + num_samples].copy()
        else:
            part1 = self.buffer[start_index:]
            part2 = self.buffer[:num_samples - len(part1)]
            return np.concatenate((part1, part2))


class LiveAudioProvider:
    """
    Erfasst Audio-Echtzeitdaten von einem Mikrofon (via PyAudio) und speichert sie im Ringpuffer.
    """
    def __init__(self, rate: int = 16000, frame_duration_ms: int = 32, device_index: int = None):
        """
        Bereitet den asynchronen Audio-Stream vor. Startet die Hardware-Erfassung noch nicht.

        Args:
            rate: Abtastrate in Hz (Standard: 16kHz für VAD-Modelle).
            frame_duration_ms: Größe der vom Mikrofon gelesenen Chunks.
            device_index: Optionaler PyAudio-Index für ein spezifisches Mikrofon.
        """
        self._rate = rate
        self.device_index = device_index
        self.chunk_size = int(rate*frame_duration_ms / 1000)
        self.buffer = AudioRingBuffer(capacity_seconds=5, rate=rate)
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.running = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)

    @property
    def rate(self) -> int:
        """
        Gibt die konfigurierte Abtastrate in Hz zurück.

         Returns:
            int: Die Abtastrate.
        """
        return self._rate

    def start(self):
        """
        Öffnet den PyAudio-Stream zur Hardware und startet den Polling-Thread.
        """
        if self.running.is_set(): return
        logger.info(f"Starting Live-Audio (Device Index: {self.device_index})...")

        try:
            self.stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self._rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=1024
            )
            self.running.set()
            self.thread.start()
        except Exception as e:
            logger.error(f"Starting Audio-Stream failed: {e}")

    def stop(self):
        """
        Signalisiert dem Polling-Thread das Ende, schließt den Hardware-Stream und räumt PyAudio-Ressourcen auf.
        """
        self.running.clear()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)

        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.audio.terminate()
        logger.info("Live-Audio stopped.")

    def _worker(self):
        """
        Hintergrund-Thread: Polled kontinuierlich Chunks vom Audio-Interface,
        konvertiert Int16 zu Float32 (Normalisierung [-1.0, 1.0]) und schreibt sie in den Ringpuffer.
        """
        while self.running.is_set():
            try:
                data = self.stream.read(1024, exception_on_overflow=False)
                # Converting to Float32 [-1.0, 1.0]
                samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                self.buffer.write(samples)
            except Exception as e:
                logger.error(f"Audio Read Error: {e}")
                break

    def get_window(self, timestamp: float, duration: float) -> np.ndarray:
        """
        Gibt die jüngsten Audiodaten aus dem Ringpuffer zurück.

        Args:
        timestamp: Ziel-Zeitpunkt in Sekunden (wird hier ignoriert).
        duration: Länge des gewünschten Fensters in Sekunden.

        Returns:
            np.ndarray: Das Audiofenster als Float32-Array.
        """
        return self.buffer.get_last(duration)


class FileAudioProvider:
    """
    Extrahiert und lädt die vollständige Audiospur aus einer Videodatei in den Arbeitsspeicher (RAM).
    """
    def __init__(self, video_path: str, rate: int = 16000):
        """
        Extrahiert die Audiospur bei initialisierung mit FFMPEG.

        Args:
            video_path: Pfad zur Quell-Videodatei.
            rate: Ziel-Abtastrate.
        """
        self.video_path = video_path
        self._rate = rate
        self.temp_path = "temp_full_audio.wav"
        self.audio_data = np.array([], dtype=np.float32)

        self._load_all()

    @property
    def rate(self) -> int:
        """
        Gibt die konfigurierte Abtastrate (Sample Rate) in Hz zurück.

        Returns:
            int: Die Abtastrate.
        """
        return self._rate

    def _load_all(self):
        """
        Führt FFmpeg synchron als Subprozess aus, extrahiert die Audiospur in eine
        temporäre WAV-Datei, lädt diese komplett in ein Numpy-Array und löscht die Temp-Datei.
        """
        logger.info(f"Extracting Audio from {self.video_path}...")
        try:
            cmd = [
                "ffmpeg", "-i", self.video_path, "-y",
                "-ac", "1", "-ar", str(self._rate),
                "-vn", self.temp_path
            ]
            subprocess.run(cmd, capture_output=True, check=True)

            with wave.open(self.temp_path, 'rb') as wf:
                n_frames = wf.getnframes()
                data = wf.readframes(n_frames)
                self.audio_data = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

            logger.info(f"Audio extracted: {len(self.audio_data) / self._rate:.2f} Seconds.")
        except Exception as e:
            logger.error(f"Reading Audio-File failed: {e}")
            self.audio_data = np.zeros(100, dtype=np.float32)
        finally:
            if os.path.exists(self.temp_path):
                os.remove(self.temp_path)

    def start(self):
        """
        Skip. Daten wurden bereits bei Initialisierung geladen.
        """
        pass

    def stop(self):
        pass

    def get_window(self, timestamp: float, duration: float) -> np.ndarray:
        """
        Schneidet ein exaktes Zeitfenster aus.
        Gibt Nullen (Padding) zurück, falls das Fenster über das Ende der Datei hinausragt.

        Args:
            timestamp: Ziel-Zeitpunkt in Sekunden.
            duration: Länge des gewünschten Fensters in Sekunden.

        Returns:
            np.ndarray: Das Audiofenster als Float32-Array.
        """
        start_sample = int(timestamp * self._rate)
        num_samples = int(duration * self._rate)

        # start boundary check. return zeros if requested sample is not available
        if start_sample >= len(self.audio_data):
            return np.zeros(num_samples, dtype=np.float32)

        end_sample = start_sample + num_samples

        if end_sample > len(self.audio_data):
            # if the last sample is out of bounds, adding zeros to the window (padding)
            valid = self.audio_data[start_sample:]
            padded = np.zeros(num_samples, dtype=np.float32)
            padded[:len(valid)] = valid
            return padded

        return self.audio_data[start_sample:end_sample]
