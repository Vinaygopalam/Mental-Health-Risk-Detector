"""Generate a larger synthetic mental health risk dataset for local development.

The script creates a 3-class CSV with columns `text` and `label`.
It is intentionally noisy and overlapping so model performance is realistic
rather than perfectly separable.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT_DIR / "dataset" / "reddit_mental_health_demo.csv"
ROWS_PER_CLASS = 1800
NOISE_RATE = 0.15
RANDOM_SEED = 42


LABELS = ["low_risk", "moderate_risk", "high_risk"]

CORE_PHRASES = {
    "low_risk": [
        "I feel steady",
        "my routine is helping",
        "I was able to focus",
        "I talked with a friend and felt better",
        "I managed the day without much trouble",
        "my mood is mostly calm",
        "I can keep up with things",
        "I took a walk and reset my thoughts",
    ],
    "moderate_risk": [
        "I feel overwhelmed",
        "I keep overthinking small things",
        "my sleep has been off",
        "it has been hard to concentrate",
        "I feel drained and stressed",
        "I am trying to cope but it is difficult",
        "I feel anxious and on edge",
        "I have been avoiding messages and people",
    ],
    "high_risk": [
        "I feel hopeless",
        "I do not feel safe with my thoughts",
        "I am thinking about hurting myself",
        "I cannot see a future for myself",
        "everything feels unbearable",
        "I need help right now",
        "I feel trapped and scared",
        "I am worried I might act on these thoughts",
    ],
}

SUPPORTING_PHRASES = {
    "low_risk": [
        "after talking to someone I trust",
        "once I got some sleep",
        "while keeping my usual routine",
        "after a quiet evening at home",
        "with a little fresh air and music",
        "as I stayed organized today",
        "while checking in with family",
    ],
    "moderate_risk": [
        "even though I am still functioning",
        "but I am trying to keep going",
        "and I do not want it to get worse",
        "while I look for a better way to handle it",
        "though I can still get through the day",
        "but it keeps coming back at night",
        "and I know I need to slow down",
    ],
    "high_risk": [
        "and I need urgent support",
        "and I do not want to be alone with it",
        "and I am afraid of what I might do",
        "so I am reaching out because it feels serious",
        "and the thoughts are getting harder to ignore",
        "which makes me feel unsafe",
        "and I need someone to help me stay safe",
    ],
}

NEUTRAL_DETAILS = [
    "this week",
    "today",
    "lately",
    "after work",
    "in the evening",
    "this morning",
    "for a while now",
    "more than usual",
]

MIXED_DETAILS = [
    "while juggling work and home life",
    "after a long day with too many thoughts",
    "while scrolling through messages I did not answer",
    "after noticing my energy is lower than usual",
    "while trying to stay present",
    "with some good moments mixed in",
    "while figuring out what to do next",
]

STYLE_ENDINGS = [
    "",
    " Honestly, it comes and goes.",
    " It is not always obvious from the outside.",
    " I am taking it one step at a time.",
    " I just wanted to be honest about it.",
    " It feels manageable for now.",
]

AMBIGUOUS_CONTEXT = {
    "low_risk": [
        "I feel stressed but I handled it well",
        "I was tired but still okay",
        "I felt down for a moment and then recovered",
        "I was anxious at first but calming down helped",
    ],
    "moderate_risk": [
        "I feel okay in the morning but stressed by night",
        "I can still work but everything takes effort",
        "I seem fine to others but I feel worn out",
        "I have some good moments mixed with a lot of pressure",
    ],
    "high_risk": [
        "I can smile in public but feel unsafe when alone",
        "I am trying to act normal but the thoughts are strong",
        "I keep going through the motions but I feel trapped",
        "I reached out once but the fear is still there",
    ],
}

FILLERS = [
    "reading comments",
    "checking my phone",
    "trying to sleep",
    "making dinner",
    "walking around the block",
    "thinking about tomorrow",
    "replying to messages",
    "taking a short break",
]


def choose_alternative_label(label: str, rng: random.Random) -> str:
    candidates = [candidate for candidate in LABELS if candidate != label]
    return rng.choice(candidates)


def build_text(label: str, rng: random.Random) -> str:
    if rng.random() < 0.35:
        base = rng.choice(AMBIGUOUS_CONTEXT[label])
    else:
        base = rng.choice(CORE_PHRASES[label])

    support = rng.choice(SUPPORTING_PHRASES[label])
    detail = rng.choice(NEUTRAL_DETAILS + MIXED_DETAILS)
    filler = rng.choice(FILLERS)
    ending = rng.choice(STYLE_ENDINGS)

    if label == "low_risk":
        text = f"{base} {support} {detail} while {filler}."
    elif label == "moderate_risk":
        text = f"{base} {support} {detail} and I keep {filler}."
    else:
        text = f"{base} {support} {detail} while I keep {filler}."

    return f"{text}{ending}".replace("  ", " ").strip()


def maybe_flip_label(label: str, rng: random.Random) -> str:
    if rng.random() >= NOISE_RATE:
        return label

    # Label noise is intentionally mild to keep the dataset realistic.
    if label == "low_risk":
        return rng.choice(["low_risk", "moderate_risk"])
    if label == "moderate_risk":
        return rng.choice(["low_risk", "moderate_risk", "high_risk"])
    return rng.choice(["moderate_risk", "high_risk"])


def generate_rows() -> list[tuple[str, str]]:
    rng = random.Random(RANDOM_SEED)
    rows: list[tuple[str, str]] = []

    for label in LABELS:
        for index in range(ROWS_PER_CLASS):
            text = build_text(label, rng)
            final_label = maybe_flip_label(label, rng)

            # Small lexical variations help avoid memorization of template text.
            if index % 7 == 0:
                text = text.replace("I ", "I really ", 1)
            if index % 11 == 0:
                text = text.replace("today", "today", 1)
            if index % 13 == 0:
                text = text.replace(".", "!", 1)

            rows.append((text, final_label))

    rng.shuffle(rows)
    return rows


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_rows()

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.writer(file_handle)
        writer.writerow(["text", "label"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()