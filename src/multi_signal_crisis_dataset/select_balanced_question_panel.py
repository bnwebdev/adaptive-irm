import hashlib

from multi_signal_crisis_dataset.panel_question import PanelQuestion


def select_balanced_question_panel(
    source_questions: tuple[PanelQuestion, ...],
    signal_columns: tuple[str, ...],
    count_per_crisis: int,
    seed: int,
) -> tuple[PanelQuestion, ...]:
    selected_questions: list[PanelQuestion] = []
    for source_crisis in signal_columns:
        candidates = [
            question
            for question in source_questions
            if question.source_crisis == source_crisis
        ]
        if len(candidates) < count_per_crisis:
            raise ValueError(
                f"Source crisis {source_crisis!r} has {len(candidates)} "
                f"candidates; at least {count_per_crisis} are required"
            )
        ranked_candidates = sorted(
            candidates,
            key=lambda question: (
                hashlib.sha256(
                    f"{seed}\0{source_crisis}\0{question.text}".encode("utf-8")
                ).hexdigest(),
                question.text,
            ),
        )
        selected_questions.extend(ranked_candidates[:count_per_crisis])

    return tuple(
        PanelQuestion(
            identifier=f"question_{position:03d}",
            text=question.text,
            source_crisis=question.source_crisis,
        )
        for position, question in enumerate(selected_questions, start=1)
    )
