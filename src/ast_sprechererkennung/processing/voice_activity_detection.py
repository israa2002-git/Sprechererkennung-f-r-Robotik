"""
Modul zur Erkennung von menschlicher Sprache in Audio-Signalen.
Integriert das vortrainierte Silero VAD-Modell (Voice Activity Detection).
"""

import numpy as np
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class VADConfig:
    """
    Konfigurationsparameter für den Voice Activity Detector.
    """
    sample_rate: int = 16000
    threshold: float = 0.5
    min_rms_threshold: float = 0.005
    use_history: bool = True


class VoiceActivityDetector:
    """
    Wrapper für das vorkompilierte Silero VAD-Modell.

    Analysiert kleine, normalisierte Audio-Chunks (typischerweise 512 Samples) und
    berechnet durch die Wahrscheinlichkeit für menschliche Sprache.
    """
    def __init__(self, config: VADConfig):
        """
        Lädt das PyTorch-Modell in den Arbeitsspeicher.

        Args:
            config: Konfigurationsobjekt mit Schwellenwerten (Thresholds).
        """
        import torch
        self.config = config
        logger.info("Initializing Silero VAD...")
        # torch.set_num_threads(1)

        try:
            self.model, _ = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                trust_repo=True,
                verbose=False
            )
            self.model.eval()
        except Exception as e:
            logger.error(f"Loading Silero VAD failed: {e}")
            raise e

        logger.info("VAD initialized.")

    def process(self, audio_chunk: np.ndarray) -> bool:
        """
        Bewertet, ob der gegebene Audio-Chunk Sprache enthält.

        Optimierung: Überprüft vor der aufwendigen Modell-Inferenz die
        Root-Mean-Square (RMS) Lautstärke, um CPU-Zyklen bei Stille zu sparen. Padded oder schneidet das Signal auf die
        vom Silero-Modell erwartete Länge.

        Args:
            audio_chunk: Normalisiertes Audio-Signal als 1D Numpy Array.
        Returns: True, wenn die Wahrscheinlichkeit für Sprache den Schwellenwert übersteigt.
        """
        import torch
        if len(audio_chunk) == 0:
            return False

        # Silero unterstützt nur spezifische Chunk-Längen
        target_length = 512
        chunk_length = len(audio_chunk)

        if chunk_length > target_length:
            audio_chunk = audio_chunk[-target_length:]
        elif chunk_length < target_length:
            pad_length = target_length - chunk_length
            audio_chunk = np.pad(audio_chunk, (0, pad_length), "constant")

        rms = np.sqrt(np.mean(audio_chunk ** 2))
        if rms < self.config.min_rms_threshold:
            return False

        tensor = torch.from_numpy(audio_chunk).unsqueeze(0)
        with torch.no_grad():
            speech_prob = self.model(tensor, self.config.sample_rate).item()

        return speech_prob > self.config.threshold