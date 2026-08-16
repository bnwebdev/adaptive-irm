QUESTION_COLUMN = "question"
QUESTION_ID_COLUMN = "question_id"
CONDITION_ID_COLUMN = "condition_id"
SOURCE_CRISIS_COLUMN = "source_crisis"
CONDITION_FAMILY_COLUMN = "condition_family"
ACTIVE_SIGNAL_COUNT_COLUMN = "active_signal_count"
ACTIVE_SIGNALS_COLUMN = "active_signals"
INCLUDES_SOURCE_CRISIS_COLUMN = "includes_source_crisis"

EXPECTED_SIGNAL_COLUMNS = (
    "wildfires",
    "cyclones",
    "earthquakes",
    "hurricanes",
    "floods",
)

QUESTIONS_PER_CRISIS = 20
EXPECTED_QUESTION_COUNT = 100
EXPECTED_CONDITION_COUNT = 32
EXPECTED_ROW_COUNT = 3200

CONDITION_FAMILIES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
)
