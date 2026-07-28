from pathlib import Path


DEFAULT_GPT2_PROFILE_PATH = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "model_profiles"
    / "gpt2.yaml"
)
DEFAULT_LLAMA_PROFILE_PATH = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "model_profiles"
    / "llama.yaml"
)
