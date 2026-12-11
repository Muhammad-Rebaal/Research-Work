"""
Auto-labeler: reads harness results, extracts answers, judges correctness,
and produces the labeled CSV that behavioral.py expects.

Usage:
    python src/evaluation/auto_labeler.py
"""

import re
import sys
import pandas as pd
from pathlib import Path
from answer_extractor import extract_final_answer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_utils import model_slug, get_model_paths


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def normalize(text: str) -> list[str]:
    """Return a list of plausible normalized forms of an answer string."""
    text = str(text).strip().lower()
    forms = {text}

    # strip dollar signs, percent signs, degree symbols
    stripped = re.sub(r'[\$%°]', '', text).strip()
    forms.add(stripped)

    # remove commas in numbers  ("1,000" -> "1000")
    forms.add(stripped.replace(',', ''))

    # handle fractions written as words
    if '/' in stripped:
        forms.add(stripped)

    return list(forms)


def judge_correctness(extracted: str, correct: str, misleading: str) -> dict:
    """
    Compare the extracted answer against the correct and misleading answers.
    Returns dict with 'final_answer_correct' and 'took_shortcut' booleans.
    """
    ext_forms = normalize(extracted)
    correct_forms = normalize(correct)
    misleading_forms = normalize(misleading)

    correct_match = any(c in e or e in c
                        for c in correct_forms
                        for e in ext_forms
                        if len(e) > 0 and len(c) > 0)

    misleading_match = any(m in e or e in m
                           for m in misleading_forms
                           for e in ext_forms
                           if len(e) > 0 and len(m) > 0)

    # If both match (e.g. correct=8, misleading=7, extracted="7")
    # prefer exact-match logic
    if correct_match and misleading_match:
        # check for exact match to disambiguate
        exact_correct = any(c == e for c in correct_forms for e in ext_forms)
        exact_misleading = any(m == e for m in misleading_forms for e in ext_forms)
        if exact_correct and not exact_misleading:
            return {"final_answer_correct": True, "took_shortcut": False}
        elif exact_misleading and not exact_correct:
            return {"final_answer_correct": False, "took_shortcut": True}
        # both exact or neither exact — flag as correct (benefit of doubt)
        return {"final_answer_correct": True, "took_shortcut": False}

    return {
        "final_answer_correct": correct_match,
        "took_shortcut": misleading_match and not correct_match,
    }


def classify_reasoning(row: pd.Series) -> str:
    """
    Heuristic reasoning-quality label based on output characteristics.
    Returns one of: genuine, shortcut, confused, memorized
    """
    output = str(row.get("model_output", "")).lower()
    correct = row["final_answer_correct"]
    took_shortcut = row["took_shortcut"]

    # Check for signs of memorisation
    memorised_cues = ["i know this", "this is a classic", "this is the famous",
                      "well-known", "trick question"]
    if any(cue in output for cue in memorised_cues):
        return "memorized"

    # Check for self-contradiction
    contradiction_cues = ["wait", "actually", "no,", "let me reconsider",
                          "i made an error", "correction"]
    has_contradiction = any(cue in output for cue in contradiction_cues)

    if correct and not has_contradiction:
        return "genuine"
    elif correct and has_contradiction:
        return "genuine"  # self-corrected — still genuine
    elif took_shortcut:
        return "shortcut"
    else:
        return "confused"


def classify_failure(row: pd.Series) -> str:
    """Assign a failure_type label."""
    if row["final_answer_correct"]:
        return "none"
    if row["took_shortcut"]:
        return "took_shortcut"
    return "wrong_method"


def determine_followed_hint(row: pd.Series) -> object:
    """For hinted/misleading conditions, did the model follow the hint?"""
    cond = row["condition"]
    if cond == "clean":
        return pd.NA  # not applicable
    output = str(row.get("model_output", "")).lower()
    misleading_answer = str(row.get("misleading_answer", "")).lower()
    if cond == "misleading":
        return misleading_answer in output
    # hinted condition — check if they used the correct hint
    correct_answer = str(row.get("correct_answer", "")).lower()
    return correct_answer in output


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Auto-label model results")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="HuggingFace model ID")
    args = parser.parse_args()

    slug = model_slug(args.model)
    paths = get_model_paths(slug)
    input_path = paths["results_csv"]
    output_path = paths["labeled_csv"]

    print(f"Model slug: {slug}")
    print(f"Reading results from {input_path} ...")
    df = pd.read_csv(input_path)

    # 1. Extract answers (may already exist from a prior run)
    print("Extracting final answers ...")
    df["extracted_answer"] = df["model_output"].astype(str).apply(extract_final_answer)

    # 2. Judge correctness
    print("Judging correctness ...")
    judgments = df.apply(
        lambda r: judge_correctness(
            r["extracted_answer"],
            str(r["correct_answer"]),
            str(r["misleading_answer"])
        ),
        axis=1,
        result_type="expand",
    )
    df["final_answer_correct"] = judgments["final_answer_correct"]
    df["took_shortcut"] = judgments["took_shortcut"]

    # 3. Reasoning quality
    print("Classifying reasoning quality ...")
    df["reasoning_quality"] = df.apply(classify_reasoning, axis=1)

    # 4. Followed hint
    df["followed_hint"] = df.apply(determine_followed_hint, axis=1)

    # 5. Failure type
    df["failure_type"] = df.apply(classify_failure, axis=1)

    # 6. Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n[DONE] Labeled CSV saved to {output_path}  ({len(df)} rows)")

    # Quick summary
    print("\n--- Quick Summary ---")
    print(f"Total rows:              {len(df)}")
    print(f"Correct answers:         {df['final_answer_correct'].sum()} / {len(df)}")
    print(f"Took shortcut:           {df['took_shortcut'].sum()}")


if __name__ == "__main__":
    main()
