def normalize_crisis_question(question: str) -> str:
    return " ".join(question.split()).casefold()
