"""
Modul zur automatischen Hardware-Erkennung für Tensor-Berechnungen.
"""

import logging

logger = logging.getLogger(__name__)

def get_optimal_device(force_cpu: bool = False):
    """
    Ermittelt das leistungsfähigste verfügbare Gerät für PyTorch-Berechnungen.
    Prüft sequenziell auf NVIDIA CUDA, Apple Silicon (MPS) und AMD/Intel (DirectML).

    Args:
        force_cpu: Erzwingt die Ausführung auf der CPU, selbst wenn Beschleuniger verfügbar sind.

    Returns:
        Ein initialisiertes `torch.device` Objekt.
    """
    import torch
    
    if force_cpu:
        logger.info("Device: CPU (erzwungen)")
        return torch.device("cpu")

    # 1. NVIDIA CUDA
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        logger.info(f"Device: CUDA ({name})")
        return torch.device("cuda")

    # 2. Apple Silicon (MPS)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logger.info("Device: MPS (Apple Silicon)")
        return torch.device("mps")

    # 3. AMD / Intel Windows (DirectML)
    try:
        import torch_directml
        if torch_directml.is_available():
            dml_device = torch_directml.device(torch_directml.default_device())
            name = torch_directml.device_name(torch_directml.default_device())
            logger.info(f"Device: DirectML ({name}) - AMD acceleration active!")
            return dml_device
    except ImportError:
        pass #ignore and use cpu als fallback
    except Exception as e:
        logger.warning(f"DirectlML could not be initialized: {e}")

    # Fallback
    logger.warning("No GPU acceleration found. Using CPU.")
    return torch.device("cpu")
