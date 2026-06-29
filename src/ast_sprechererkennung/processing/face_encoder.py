"""
Dieses Modul bietet verschiedene Backends (PyTorch, ONNX), um Gesichter in Embeddings zu transformieren.
Diese dienen als Grundlage für den Vergleich und das Wiedererkennen von Personen.
"""

from typing import Protocol, Optional, Union, Any
import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)


class FaceEncoder(Protocol):
    """
    Schnittstellendefinition für den FaceEncoder.
    Jeder Encoder muss eine Methode bereitstellen, die ein Bildsegment entgegennimmt und ein Embedding zurückgibt.
    """
    def get_embedding(self, face_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        Extrahiert das Embedding aus einem Bildausschnitt.

        Args:
            face_crop: Ein Bild (als Numpy-Array) des ausgeschnittenen Gesichts (in BGR).

        Returns:
            Ein normalisiertes Numpy-Array des Embeddings oder None bei Fehlern.
        """
        ...

class FaceNetEncoder:
    """
    Implementierung des FaceNet-Encoders mittels PyTorch.
    Nutzt ein vortrainiertes InceptionResnetV1-Modell (vggface2),
    um Gesichert in einen 512-dimensionalen Raum abzubilden.
    """
    def __init__(self, device: Union[str, Any] = 'cpu'):
        """
        Initialisiert das Pytorch-Modell auf dem angegebenen Gerät.

        Args:
            device: Gerät das die Berechnungen durchführt ("cpu" oder "cuda")
        """
        import torch
        from facenet_pytorch import InceptionResnetV1
        
        self.device = device
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

    def get_embedding(self, face_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        Berechnet das Embedding mittels PyTorch/InceptionResnetV1.

        Das Bild wird auf 160x160 Pixel skaliert und die Pixelwerte auf den Bereich [0,1] normalisiert,
        bevor das Modell aufgerufen wird. Das Ergebnis wird L2-normalisiert.
        Args:
            face_crop: Ein Bild (als Numpy-Array) des ausgeschnittenen Gesichts (in BGR).

        Returns:
            Ein 512-Dimensionaler, L2-normalisierter Vektor oder None
        """
        import torch
        
        if face_crop.size == 0:
            return None

        # Preprocessing für FaceNet (160x160, normalisiert)
        try:
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)

            face_resized = cv2.resize(face_rgb, (160, 160))
            face_tensor = torch.from_numpy(face_resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            face_tensor = face_tensor.to(self.device)

            with torch.no_grad():
                embedding = self.resnet(face_tensor).cpu().numpy().flatten()
                
            # L2-Normalize Embedding (Kompatibilität für Kosinus-Distanz)
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
                
            return embedding

        except Exception as e:
            return None


class OnnxFaceEncoder:
    """
    Universeller Encoder für ONNX-basierte Modelle (z.B. FaceNet oder ArcFace).

    Ermöglicht die Inferenz mittels ONNX-Runtime und passt die Vorverarbeitung automatisch an das erkannte Modell an.
    """
    def __init__(self, model_path: str = "models/facenet.onnx", device: str = 'cpu', num_threads: int = None):
        """
        Lädt das ONNX-Modell und konfiguriert die Runtime-Provider.

        Args:
            model_path: Pfad zur .onnx Modelldatei.
            device: Bevorzugtes Gerät ("cpu" oder "cuda")
            num_threads: Optionale Begrenzung der Threads für die Inferenz (Inkonsistent)
        """

        import onnxruntime as ort

        # Default: FaceNet (160x160, range 0..1)
        self.input_size = (160, 160)
        self.mean = 0.0
        self.std = 255.0
        
        lower_path = model_path.lower()
        if "arcface" in lower_path or "mobile" in lower_path or "buffalo" in lower_path:
            # ArcFace / InsightFace erwartet 112x112 und range -1..1
            self.input_size = (112, 112)
            self.mean = 127.5
            self.std = 127.5
            logger.info(f"Detected ArcFace model. Using input size {self.input_size} and mean/std normalization.")

        available_providers = ort.get_available_providers()
        requested_providers = [
            'DmlExecutionProvider',    # DirectML (Windows - AMD/Intel/NVIDIA)
            'CUDAExecutionProvider',   # CUDA (NVIDIA)
            'ROCMExecutionProvider',   # ROCm (AMD Linux)
            'CoreMLExecutionProvider', # CoreML (macOS)
            'CPUExecutionProvider'     # Default CPU
        ]

        providers = [p for p in requested_providers if p in available_providers]
        
        # Force CPU
        if device == 'cpu':
             providers = ['CPUExecutionProvider']

        logger.info(f"ONNX Runtime requested Providers: {providers}")

        sess_options = ort.SessionOptions()
        if num_threads is not None:
            logger.info(f"Limiting ONNX threads: intra_op={num_threads}, inter_op=1")
            sess_options.intra_op_num_threads = num_threads
            sess_options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(model_path, providers=providers, sess_options=sess_options)
        self.input_name = self.session.get_inputs()[0].name

    def get_embedding(self, face_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        Führt die Inferenz des geladenen ONNX-Modells aus
        und führt die Modell-spezifische Skalierung und Normalisierung durch.

        Args:
            face_crop: Ein Bild (als Numpy-Array) des ausgeschnittenen Gesichts (in BGR).

        Returns:
            Ein normalisierter Vektor oder None.
        """
        if face_crop.size == 0:
            return None

        try:
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            face_resized = cv2.resize(face_rgb, self.input_size)
            
            # Preprocessing: Transponiere zu (1, 3, H, W) und normalisieren
            # Formel: (x - mean) / std
            face_input = face_resized.transpose(2, 0, 1).astype(np.float32)
            face_input = (face_input - self.mean) / self.std
            
            face_input = np.expand_dims(face_input, axis=0)

            outputs = self.session.run(None, {self.input_name: face_input})
            embedding = outputs[0].flatten()
            
            # L2-Normalize Embedding (Kompatibilität für Kosinus-Distanz)
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            return embedding

        except Exception as e:
            logger.error(f"ONNX Inference Error: {e}")
            return None