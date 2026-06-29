"""
Einstiegspunkt für das Sprechererkennung-System.
Diese Datei übernimmt das Parsen der Kommandozeilenargumente,
die Initialisierung der Komponenten und die Konfiguration der Pipeline.
"""

import argparse
import logging
import signal
import sys
from argparse import Namespace
from pathlib import Path
from typing import Sequence

from ast_sprechererkennung import Pipeline
from ast_sprechererkennung.io_devices import (
    FileAudioProvider, LiveAudioProvider,
    FileVideoProvider, LiveVideoProvider, SimulatedLiveVideoProvider
)
from ast_sprechererkennung.pipeline import PipelineConfig
from ast_sprechererkennung.processing import (
    FaceDetector, FaceLandmarkDetector, FaceMeshConfig, FaceNetEncoder,
    FaceTracker, SpeechAnalyzer, SpeechAnalyserConfig,
    VoiceActivityDetector, VADConfig,
    Visualizer, VisualizerConfig, TestDataCollector
)
from ast_sprechererkennung.utility import setup_logging, get_optimal_device, Benchmark


def parse_arguments(args: Sequence[str] | None = None) -> Namespace:
    """
    Parst die Kommandozeilenargumente der Anwendung.

    Args:
        args: Eine Liste von Argumenten oder None

    Returns: Ein Objekt, das die geparsten Argumente als Attribute enthält.
    """
    parser = argparse.ArgumentParser(description="Speaker identification")
    parser.add_argument(
        "-f", "--file",
        type=valid_file,
        help="Loading a Video instead of a Live-Feed")
    parser.add_argument(
        "-d", "--debug",
        action="store_true",
        help="Activating additional Logging")
    parser.add_argument(
        "-v", "--visualizer",
        action="store_true",
        help="Activates Visualizer")
    parser.add_argument(
        "-t", "--test-output",
        type=str,
        help="Save speaker activity to a specified file")
    parser.add_argument(
        "-s", "--simulation",
        action="store_true",
        help="Loading a Video running it in simulation mode. Tossing frames if the pipeline is slow")
    parser.add_argument(
        "-ng", "--no-gpu",
        action="store_true",
        help="Deactivating gpu features"
    )
    parser.add_argument(
        "-a", "--audio",
        action="store_true",
        help="Enables audio features (VAD)"
    )
    parser.add_argument(
        "-b", "--benchmark",
        type=str,
        help="Path to save benchmark JSON data (enables benchmarking)"
    )
    parser.add_argument(
        "-o", "--onnx",
        nargs='?',
        const="models/facenet.onnx",
        help="Use ONNX backend for face encoding. Optionally provide a model path (defaults to models/facenet.onnx)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Similarity threshold for face tracking (lower = stricter, higher = looser). Default: 0.4"
    )
    parser.add_argument(
        "--threads",
        type=int,
        help="Limit the number of threads used by ONNX Runtime (can useful for reducing CPU load on laptops, but no guarantees)"
    )
    return parser.parse_args(args)


def valid_file(path: str) -> Path | None:
    """
    Validiert einen Dateipfad, der über die Kommandozeile übergeben wurde.
    Prüft, ob der Pfad existiert und tatsächlich auf eine Datei verweist.

    Args:
        path (str): Der zu validierende Pfad als String.

    Returns:
        Path | None: Pfad bei Erfolg, sonst wird ein ArgumentTypeError ausgelöst.
    """

    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise argparse.ArgumentTypeError(f"File '{path}' does not exist.")
    if not p.is_file():
        raise argparse.ArgumentTypeError(f"Path '{path}' is not a File.")
    return p


def main():
    """
    Zentraler Einstiegspunkt der Anwendung. Initialisiert das Logging, parst Argumente,
    konfiguriert alle notwendigen Module (Kamera, Detektoren) und startet die Verarbeitungs-Pipeline.
    Behandelt zudem Signale für ein sauberes Herunterfahren des Systems.
    """
    # Logging-Setup
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("Program starting...")

    # Befehlszeilenargumente parsen
    args = parse_arguments()

    # Settings
    vad_config = VADConfig()
    analyzer_config = SpeechAnalyserConfig()
    pipeline_config = PipelineConfig()
    if args.debug:
        pipeline_config.debug_mode = True
        
    face_mesh_config = FaceMeshConfig()
    visualizer_config = VisualizerConfig()

    pipeline = None

    try:
        benchmark = Benchmark(output_path=args.benchmark)
        
        # --- Benchmark Metadata Setup ---
        benchmark.set_metadata("hardware_mode", "CPU" if args.no_gpu else "GPU/CUDA")
        if args.file:
            benchmark.set_metadata("video_file", str(args.file))
            benchmark.set_metadata("mode", "simulation" if args.simulation else "file")
        else:
            benchmark.set_metadata("video_file", "Live-Camera")
            benchmark.set_metadata("mode", "live")
            
        benchmark.set_metadata("audio_enabled", args.audio)
        benchmark.set_metadata("similarity_threshold", args.threshold)
        
        face_detector = FaceDetector(model_selection=1)
        landmark_detector = FaceLandmarkDetector(face_mesh_config)

        # Auswahl des Face-Encoders basierend auf den Argumenten
        if args.onnx:
            from ast_sprechererkennung.processing.face_encoder import OnnxFaceEncoder
            logger.info(f"Using ONNX Face Encoder with model: {args.onnx}")
            
            benchmark.set_metadata("encoder_model_path", str(args.onnx))
            benchmark.set_metadata("encoder_backend", "ONNX")
            
            face_encoder = OnnxFaceEncoder(
                model_path=args.onnx, 
                device='cuda' if not args.no_gpu else 'cpu',
                num_threads=args.threads
            )
        else:
            logger.info("Using PyTorch Face Encoder (InceptionResnetV1)")
            benchmark.set_metadata("encoder_backend", "PyTorch")
            benchmark.set_metadata("encoder_model_path", "InceptionResnetV1 (pretrained)")
            
            device = get_optimal_device(args.no_gpu)
            face_encoder = FaceNetEncoder(device=device)

        face_tracker = FaceTracker(similarity_threshold=args.threshold, id_expiry_seconds=20)
        test_data_collector = TestDataCollector(args.test_output)

        # Quelle initialisieren (Live oder Datei)
        if args.file:
            if args.simulation:
                logger.info(f"Starting in Simulation-Mode: {args.file}")
                video_source = SimulatedLiveVideoProvider(str(args.file))
            else:
                logger.info(f"Starting in File-Mode: {args.file}")
                video_source = FileVideoProvider(str(args.file))
        else:
            logger.info(f"Starting in Live-Mode")
            video_source = LiveVideoProvider()

        audio_source = None
        vad = None
        if args.audio:
            audio_source = FileAudioProvider(str(args.file)) if args.file else LiveAudioProvider()
            vad = VoiceActivityDetector(vad_config)

        visualizer = Visualizer(visualizer_config) if args.visualizer else None

        def analyzer_factory():
            return SpeechAnalyzer(analyzer_config)

        pipeline = Pipeline(
            audio=audio_source,
            video=video_source,
            face_detector=face_detector,
            landmark_detector=landmark_detector,
            face_encoder=face_encoder,
            face_tracker=face_tracker,
            vad=vad,
            speech_analyzer_factory=analyzer_factory,
            visualizer=visualizer,
            config=pipeline_config,
            test_data_collector=test_data_collector,
            benchmark=benchmark
        )

        def signal_handler(sig, frame):
            logger.info("Shutdown signal received! Stopping pipeline...")
            pipeline.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)

        try:
            pipeline.start()
        except KeyboardInterrupt:
            pipeline.stop()
    except Exception as e:
        logger.critical("Initialization Error", exc_info=True)
        sys.exit(1)
    finally:
        if pipeline:
            pipeline.stop()
        logger.info("Program finished.")


if __name__ == "__main__":
    main()
