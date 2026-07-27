import os


def read_hugging_face_token() -> str | None:
    return os.getenv("HF_TOKEN")
