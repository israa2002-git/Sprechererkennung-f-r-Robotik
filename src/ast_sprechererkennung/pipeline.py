"""
Zentrale Pipeline für die Sprechererkennung.

Dieses Modul bildet das Rückgrat der Anwedung. Es koordiniert den Datenfluss zwischen
Video- und (optionalen) Audioquellen sowie den verschiedenen Analyse-Komponenten
(Gesichtserkennung, Tracking, Sprachanalyse).
Die Verarbeitung erfolgt in einer Schleife, die Ergebnisse für die Visualisierung und Evaluation bereitstellt.
"""

import time
import logging
import threading
import cv2
from typing import Optional
from dataclasses import dataclass

# IO
from ast_sprechererkennung.io_devices import AudioProvider, VideoProvider

# Processing / Math
from ast_sprechererkennung.processing import (
    FaceDetector, FaceLandmarkDetector, FaceTracker, FaceEncoder,
    TestDataCollector, VoiceActivityDetector, Visualizer, VisualizationData
)
from ast_sprechererkennung.processing import geometry
from ast_sprechererkennung.utility import Benchmark

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """
    Konfigurationseinstellungen für die Pipeline.
    """
    vad_window_duration: float = 0.032
    analyzer_frame_rate: int = 30
    debug_mode: bool = False

class Pipeline:
    """
    Zentrale Klasse zur Steuerung des Sprechererkennung-Datenflusses.

    Verknüpft die Quellen mit den Analyse-Modulen (Gesichtserkennung, Tracking, Sprachanalyse)
    """
    def __init__(self,
                 audio: Optional[AudioProvider],
                 video: VideoProvider,
                 face_detector: FaceDetector,
                 landmark_detector: FaceLandmarkDetector,
                 face_encoder: FaceEncoder,
                 face_tracker: FaceTracker,
                 vad: VoiceActivityDetector,
                 speech_analyzer_factory,
                 test_data_collector: TestDataCollector = None,
                 visualizer: Visualizer = None,
                 config: PipelineConfig = PipelineConfig(),
                 benchmark: Benchmark = None):
        """
        Initialisiert die Pipeline und bereitet alle Komponenten vor.

        Args:
            audio: Provider für die Audio-Eingabe (optional)
            video: Provider für die Video-Eingabe (Kamera oder Datei)
            face_detector: Modul zum Auffinden von Gesichtern.
            landmark_detector:  Modul für Gesichtspunkte / Landmarks.
            face_encoder: Erzeugt Embeddings der Gesichter.
            face_tracker: Verfolgt Personen über mehrere Frames hinweg.
            vad: Erkennt, ob Audio-Stream Sprache vorhanden ist.
            speech_analyzer_factory: Erzeugt Analyser für neue Sprecher-IDs.
            test_data_collector: Speichert Ergebnisse für spätere Evaluation.
            visualizer: Visualisiert die Ergebnisse im Videobild.
            config: Allgemeine Pipeline Konfiguration.
            benchmark: Misst die Laufzeit der einzelnen Schritte.
        """

        self.cfg = config
        self.benchmark = benchmark or Benchmark()

        # IO
        self.audio = audio
        self.video = video

        # Komponenten
        self.face_detector = face_detector
        self.landmark_detector = landmark_detector
        self.face_encoder = face_encoder
        self.face_tracker = face_tracker
        self.test_data_collector = test_data_collector
        self.vad = vad
        self.visualizer = visualizer

        # Zustand
        self.is_running = threading.Event()
        # Einzigartiger Analyser pro Sprecher-ID
        self.analyzers = {}
        self.speech_analyzer_factory = speech_analyzer_factory

    def start(self):
        """
        Startet die Datenquellen und beginnt mit der Verarbeitung in der Main-Loop.
        """

        if self.is_running.is_set(): return
        logger.info("Starting Pipeline...")

        if self.audio:
            self.audio.start()
        self.video.start()
        self.is_running.set()

        self._main_loop()

    def stop(self):
        """
        Beendet die Pipeline, schließt alle Provider und speichert Benchmarks / Testdaten.
        """

        self.is_running.clear()

        if self.audio:
            self.audio.stop()

        self.video.stop()

        if self.visualizer:
            self.visualizer.stop()
        if self.test_data_collector:
            self.test_data_collector.save()
        self.benchmark.save()
        logger.info("Pipeline stopped.")

    def _main_loop(self):
        """
        Führt die kontinuierliche Analyse der Audio- und Video-Frames durch.
        Liest Frames ein, erkennt Gesichter, berechnet Mundbewegungen und kombiniert diese Informationen,
        um Sprecher zu identifizieren.
        Die Ergebnisse werden an den Visualizer und den TestDataCollector weitergegeben.
        """
        absolute_frame_idx = 0
        fps_window_counter = 0
        t_last_log = time.time()

        is_audio_active = None  # default None für bildbasiertes system
        
        video_fps = 30.0
        if hasattr(self.video, 'fps') and self.video.fps > 0:
            video_fps = self.video.fps
            
        self.benchmark.start_pipeline()

        while self.is_running.is_set():
            loop_start = time.time()
            self.benchmark.start_frame(absolute_frame_idx)

            with self.benchmark.measure("io_read"):
                data = self.video.read()
                
            if data is None:
                logger.info("Video Stream end.")
                self.benchmark.stop_pipeline(absolute_frame_idx, video_fps)
                break

            video_ts, frame = data
            h, w, _ = frame.shape

            if self.audio and self.vad:
                with self.benchmark.measure("VAD"):
                    audio_chunk = self.audio.get_window(video_ts, self.cfg.vad_window_duration)
                    is_audio_active = self.vad.process(audio_chunk)

            vis_data_list = []
            with self.benchmark.measure("FaceDetector"):
                boxes = self.face_detector.detect(frame)

            for bbox in boxes:
                x, y, x2, y2 = bbox.xyxy
                face_crop = frame[y:y2, x:x2]

                with self.benchmark.measure("FaceEncoder"):
                    embedding = self.face_encoder.get_embedding(face_crop)
                if embedding is None: continue

                with self.benchmark.measure("FaceTracker"):
                    face_id = self.face_tracker.get_id(embedding)

                with self.benchmark.measure("LandmarkDetector"):
                    local_landmarks = self.landmark_detector.process(face_crop)

                is_speaking = False
                confidence = 0.0
                global_lm = None

                if local_landmarks:

                    global_lm = geometry.map_landmarks_to_global(local_landmarks, bbox)
                    nmo = geometry.calculate_normalized_mouth_opening(global_lm)
                    inner_outer_ratio = geometry.calculate_inner_outer_lip_ratio(global_lm)

                    if face_id not in self.analyzers:
                        self.analyzers[face_id] = self.speech_analyzer_factory()
                        logger.info(f"New Analyser for ID {face_id}")

                    with self.benchmark.measure("SpeechAnalyzer"):
                        is_speaking, confidence, _ = self.analyzers[face_id].process_sample(
                            audio_detected=is_audio_active,
                            mouth_ratio=nmo,
                            inner_outer_ratio=inner_outer_ratio
                        )
                else:  # entfernt Landmark "flickering", wenn eine BoundingBox erkannt wurde, aber kein FaceMesh.
                    if face_id in self.analyzers:
                        analyser = self.analyzers[face_id]
                        confidence = analyser.smoothed_confidence
                        is_speaking = analyser.is_speaking_state

                        logger.debug(f"Mesh drop on ID {face_id} at {video_ts:.2f}s."
                                     f"Holding last confidence value: {confidence:.2f}")

                vis_data_list.append(VisualizationData(
                    face_id=face_id,
                    bbox=(bbox.x, bbox.y, bbox.w, bbox.h),
                    is_speaking=is_speaking,
                    confidence=confidence,
                    landmarks=global_lm if self.cfg.debug_mode else None
                ))

            current_frame_ids = set()
            for vis_data in vis_data_list:
                current_frame_ids.add(vis_data.face_id)
                if self.test_data_collector:
                    self.test_data_collector.update(video_ts, vis_data.face_id, vis_data.is_speaking)

            if self.test_data_collector:
                self.test_data_collector.frame_done(video_ts, current_frame_ids)

            if self.visualizer:
                self.visualizer.draw_scene(frame, vis_data_list)
                self.visualizer.show(frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.benchmark.end_frame(len(boxes))
                    self.benchmark.stop_pipeline(absolute_frame_idx + 1, video_fps)
                    self.stop()
                    continue

            absolute_frame_idx += 1
            fps_window_counter += 1
            if loop_start - t_last_log > 5.0:
                fps = fps_window_counter / (time.time() - t_last_log)
                logger.info(f"Pipeline running with {fps:.1f} FPS")
                fps_window_counter = 0
                t_last_log = time.time()

            self.benchmark.end_frame(len(boxes))
