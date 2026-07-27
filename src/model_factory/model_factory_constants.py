from pathlib import Path


DEFAULT_LLAMA_PROFILE_PATH = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "model_profiles"
    / "llama.yaml"
)
