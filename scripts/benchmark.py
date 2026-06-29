import os
import sys
import subprocess
import glob
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_FOOTAGE_DIR = PROJECT_ROOT / "resources" / "test_footage"
BENCHMARK_DIR = PROJECT_ROOT / "resources"/ "benchmark"
SRC_DIR = PROJECT_ROOT / "src"

CONFIGURATION = [
    {
        "name": "pytorch",
        "args": []
    },
    {
        "name": "facenet_onnx",
        "args": ["--onnx", "models/facenet.onnx"]
    },
    {
        "name": "arcface_r50",
        "args": ["--onnx", "models/arcface_r50.onnx"]
    },
    {
        "name": "arcface_mobile",
        "args": ["--onnx", "models/arcface_mobile.onnx"]
    }
]

def main():
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

    video_files = []
    video_files.extend(glob.glob(str(TEST_FOOTAGE_DIR / "*.mp4")))
    video_files.extend(glob.glob(str(TEST_FOOTAGE_DIR / "*.webm")))

    if not video_files:
        logger.error(f"No videos found in {TEST_FOOTAGE_DIR}.")
        return

    logger.info(f"Found {len(video_files)} videos.")

    for video_path_string in video_files:
        video_path = Path(video_path_string)
        video_name = video_path.stem

        logger.info(f"Processing {video_name}")

        for config in CONFIGURATION:
            config_name = config["name"]
            out_json = BENCHMARK_DIR / f"{video_name}_{config_name}.json"

            logger.info(f" -> Running config: {config_name}")

            cmd = [
                sys.executable, "-m", "ast_sprechererkennung.main", "--file", str(video_path), "--benchmark", str(out_json)
            ]
            cmd.extend(config["args"])

            try:
                env = os.environ.copy()
                env["PYTHONPATH"] = str(SRC_DIR)

                subprocess.run(
                    cmd,
                    env=env,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                logger.info(f"Finished running {config_name}")
            except subprocess.CalledProcessError as e:
                logger.error(f"[FAILED] Error running {config_name} on {video_name}")
                logger.error(f"Error details: {e.stderr}")

if __name__ == "__main__":
    main()