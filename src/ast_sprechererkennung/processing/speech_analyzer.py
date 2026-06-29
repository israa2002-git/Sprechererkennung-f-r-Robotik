"""
Modul zur Analyse von Sprechbewegungen.

Kombiniert visuelle Merkmale (Mundöffnung, Bewegungsintensität) und optionale Audioinformationen,
um die Wahrscheinlichkeit zu berechnen, ob eine Person gerade spricht. Enthält Logik zur Kalibrierung
und Rauschunterdrückung.
"""

import collections
import logging
import math
import statistics
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpeechAnalyserConfig:
    """<
    Konfiguration für den Sprach-Analyser.
    """
    frame_rate: int = 30
    history_duration: float = 0.6
    calibration_duration: float = 3.0

    initial_mouth_threshold: float = 0.005  # Schwellenwert der Mundöffnung (für geöffneten Mund, nicht für Bewegung)
    dynamic_threshold_offset: float = 0.01
    calibration_stability_threshold: float = 0.01

    audio_weight: float = 1.0
    mouth_open_weight: float = 0.1
    mouth_motion_weight: float = 2.0

    # Hysterese
    threshold_on: float = 0.60
    threshold_off: float = 0.30

    # EMA (exponential moving average) Smoothing
    smoothing_alpha: float = 0.4

    sigma_noise: float = 0.004  # Geschätzte Standardabweichung der Mundöffnung bei Stille (Rauschen)
    sigma_speech: float = 0.04  # Geschätzte Standardabweichung der Mundöffnung bei Sprechen (Rauschen)

class Calibration:
    """
    Verwaltet die Kalibrierung der Mundöffnung.
    Ermittelt kontinuierlich das untere Quantil der Mundöffnung im Ruhezustand, um individuelle Unterschiede
    und Tracking-Rauschen auszugleichen.
    """

    def __init__(self, history_length: int, initial_value: float, offset: float):
        self.history = collections.deque(maxlen=history_length)
        self.baseline = initial_value
        self.offset = offset
        self.min_samples = 20

    def update(self, value: float, is_stable: bool):
        """
        Aktualisiert die Baseline mit einem neuen Messwert.
        Args:
            value: der aktuelle Wert der Mundöffnung.
            is_stable: Gibt an, ob das Gesicht aktuell ruhig gehalten wird.
        """
        self.history.append(value)

        if is_stable and len(self.history) >= self.min_samples:
            try:
                current_base = statistics.quantiles(self.history, n=10)[0]
            except statistics.StatisticsError:
                current_base = min(self.history)

            # Exponential Moving Average
            alpha = 0.05
            self.baseline = (alpha * current_base) + ((1 - alpha) * self.baseline)

    def get_threshold(self) -> float:
        return self.baseline + self.offset


class LikelihoodScorer:
    """
    Berechnet die Wahrscheinlichkeiten basierend auf Normalverteilungen.
    Vergleicht die aktuelle Bewegungsintensität mit Modelle für "Stille" und "Sprechen", um ein
    Log-Likelihood Verhältnis (LLR) zu bilden.
    """
    def __init__(self, sigma_noise: float, sigma_speech: float):
        self.sigma_noise = sigma_noise
        self.sigma_speech = sigma_speech
        # Vorab-Berechnung von Konstanten
        self.log_sigma_noise = math.log(sigma_noise) if sigma_noise > 0 else 0
        self.log_sigma_speech = math.log(sigma_speech) if sigma_speech > 0 else 0
        self.sqrt_pi = math.log(math.sqrt(math.pi * 2))

    def _log_gaussian_pdf(self, x, sigma, log_sigma):
        """
        Berechnet den natürlichen Logarithmus der Wahrscheinlichkeitsdichte.
        Nutzt eine vor-optimierte Formel der Normalverteilung um ln(P(x)) zu bestimmen.

        Args:
            x: Der aktuelle Messwert (z.B. Standardabweichung).
            sigma: Die Standardabweichung der Verteilung.
            log_sigma: Der bereits vorberechnete natürliche Logarithmus von sigma.

        Returns:
            Der logarithmierter Wahrscheinlichkeitswert. -1e9 wird zurückgegeben bei ungültigem sigma.
        """
        if sigma <= 0: return -1e9

        constant_term = -self.sqrt_pi - log_sigma
        exponent_term = -0.5 * (x / sigma) ** 2
        return constant_term + exponent_term

    def calculate_motion_llr(self, std_dev: float) -> float:
        """
        Berechnet das Log-Likelihood-Verhältnis für die Lippenbewegung.

        Args:
            std_dev: Standardabweichung der Mundöffnung über das Zeitfenster.

        Returns: Log-Likelihood Ratio: ln(P(Speech)) - ln(P(Noise)).
                 Ein positiver Wert für "Sprechen", ein negativer für "Stille".
        """
        ll_noise = self._log_gaussian_pdf(std_dev, self.sigma_noise, self.log_sigma_noise)
        ll_speech = self._log_gaussian_pdf(std_dev, self.sigma_speech, self.log_sigma_speech)
        return ll_speech - ll_noise

    @staticmethod
    def sigmoid(x: float) -> float:
        """
        Überführt einen Wert in den Bereich [0.0, 1.0].

        Dies dient zur Umwandlung des Log-Likelihood-Verhältnisses in eine interpretierbare Wahrscheinlichkeit.
        Enthält Schutz gegen extreme Eingabewerte.
        Args:
            x: Der Eingangswert (LLR)

        Returns:
            Ein Wert zwischen 0.0 und 1.0

        """

        if x > 20: return 1.0
        if x < -20: return 0.0
        return 1.0 / (1.0 + math.exp(-x))

    def _gaussian_pdf(self, x, sigma):
        if sigma <= 0: return 0.0
        return (1.0 / (sigma * 2.5066)) * math.exp(-0.5 * (x / sigma) ** 2)

    def calculate_motion_score(self, std_dev: float) -> float:
        """
        Veraltete Methode zur Score-Berechnung (Deprecated).
        Stattdessen `calculate_motion_llr` und `sigmoid` nutzen.

        Args:
            std_dev: Standardabweichung der Mundöffnung.

        Returns:
            Ein normalisierter Wahrscheinlichkeits-Score zwischen 0.0 und 1.0.
        """
        l_noise = self._gaussian_pdf(std_dev, self.sigma_noise)
        l_speech = self._gaussian_pdf(std_dev, self.sigma_speech)

        if l_noise < 1e-9:
            ratio = 100.0
        else:
            ratio = l_speech / l_noise

        return ratio / (ratio + 1)


class SpeechAnalyzer:
    """
    Klasse zur Bestimmung des Sprechstatus einer Person.

    Enthält Kalibrierung, statistisches Scoring und zeitliche Glättung (EMA),
    um eine Entscheidung über Sprecheraktivität zu treffen.
    """
    def __init__(self, config: SpeechAnalyserConfig):
        """
        Initialisiert den Analyser für ein spezifisches Gesicht.

        Erstellt individuelle Instanzen für die Kalibrierung, das statistische Scoring
        sowie den Speicher für Video/Audio History.

        Args:
            config: Konfigurationsobjekt mit Schwellenwerten und Gewichten
        """
        self.config = config

        self.calibration = Calibration(
            history_length=int(config.calibration_duration * config.frame_rate),
            initial_value=config.initial_mouth_threshold,
            offset=config.dynamic_threshold_offset
        )

        self.scorer = LikelihoodScorer(config.sigma_noise, config.sigma_speech)

        history_length = int(config.history_duration * config.frame_rate)
        self.audio_history = collections.deque(maxlen=history_length)
        self.mouth_history = collections.deque(maxlen=history_length)

        self.smoothed_confidence = 0.0
        self.is_speaking_state = False

    def process_sample(self, audio_detected: Optional[bool], mouth_ratio: float, inner_outer_ratio: float):
        """
        Evaluiert alle Merkmale, um den aktuellen Sprechstatus zu bestimmen.

        Ablauf:
            1. Validierung der Mundöffnung mittels inner_outer_ratio.
            2. Aktualisierung der zeitlichen Historie (Mund & Audio).
            3. Dynamische Kalibrierung der Baseline im Ruhezustand (keine Bewegung der Lippen).
            4. Berechnet die Standardabweichung der Mund-Historie
            5. Berechnung der Bewegungs-Wahrscheinlichkeit (LLR).
            6. Kombination der gewichteten Wahrscheinlichkeiten (Motion, Mouth-Opening, optional Audio).
            7. Zeitliche Glättung des Ergebnisses (EMA) und Hysterese.

        Args:
            audio_detected: true, wenn VAD Sprache erkannt hat; None, wenn deaktiviert.
            mouth_ratio: Aktuelle vertikale Mundöffnung (normalisiert).
            inner_outer_ratio: Verhältnis zur Unterscheidung von Sprech- vs. Mimik-Bewegungen.

        Returns:
            Ein Tupel (is_speaking, confidence, is_mouth_active),
            wobei is_speaking den finalen binären Status nach Hysterese angibt.
        """
        effective_mouth_ratio = mouth_ratio
        if inner_outer_ratio < 0.10:
            effective_mouth_ratio = 0.0

        audio_value = 1.0 if audio_detected else 0.0
        self.audio_history.append(audio_value)
        self.mouth_history.append(effective_mouth_ratio)

        if len(self.mouth_history) < 2:
            return False, 0.0, False

        mouth_std_dev = statistics.stdev(self.mouth_history)

        # Debug: Analysing values
        # print(f"stddev: {mouth_std_dev:.5f} | Ratio: {mouth_ratio:.3f}")

        is_stable = mouth_std_dev < self.config.calibration_stability_threshold
        self.calibration.update(effective_mouth_ratio, is_stable)

        #if mouth_std_dev < 0.004:
        #    motion_llr = -10.0
        #else:

        motion_llr = self.scorer.calculate_motion_llr(mouth_std_dev)
        motion_prob = self.scorer.sigmoid(motion_llr)

        threshold = self.calibration.get_threshold()
        open_count = sum(1 for m in self.mouth_history if m > threshold)
        open_prob = open_count / len(self.mouth_history)

        total_score = 0.0
        total_weight = 0.0

        total_score += motion_prob * self.config.mouth_motion_weight
        total_weight += self.config.mouth_motion_weight

        total_score += open_prob * self.config.mouth_open_weight
        total_weight += self.config.mouth_open_weight

        if audio_detected is not None:
            audio_prob = statistics.mean(self.audio_history)
            total_score += audio_prob * self.config.audio_weight
            total_weight += self.config.audio_weight

        raw_confidence = total_score / total_weight if total_weight > 0 else 0.0
        alpha = self.config.smoothing_alpha
        self.smoothed_confidence = (alpha * raw_confidence) + ((1 - alpha) * self.smoothed_confidence)

        if self.smoothed_confidence > self.config.threshold_on:
            self.is_speaking_state = True
        elif self.smoothed_confidence < self.config.threshold_off:
            self.is_speaking_state = False

        is_mouth_active = open_prob > 0.2

        return self.is_speaking_state, self.smoothed_confidence, is_mouth_active
