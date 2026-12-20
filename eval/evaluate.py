"""Evaluate estimated recipe quantity ranges against weighed ground-truth bowls."""

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Optional

# Approximate volume-to-milliliter conversions for common kitchen cues
UNIT_TO_ML: dict[str, float] = {
    "g": 1.0,
    "gram": 1.0,
    "grams": 1.0,
    "kg": 1000.0,
    "ml": 1.0,
    "l": 1000.0,
    "liter": 1000.0,
    "tsp": 5.0,
    "teaspoon": 5.0,
    "teaspoons": 5.0,
    "chammach": 5.0,
    "tbsp": 15.0,
    "tablespoon": 15.0,
    "tablespoons": 15.0,
    "katori": 150.0,
    "bowl": 150.0,
    "cup": 240.0,
    "cups": 240.0,
    "pinch": 0.7,
    "chutki": 0.7,
    "handful": 25.0,
    "mutthi": 25.0,
}

# Approximate ingredient densities (g / ml)
INGREDIENT_DENSITY: dict[str, float] = {
    "ghee": 0.91,
    "milk": 1.03,
    "doodh": 1.03,
    "sugar": 0.85,
    "cheeni": 0.85,
    "carrot": 0.55,
    "carrots": 0.55,
    "gajar": 0.55,
    "khoya": 0.95,
    "mawa": 0.95,
    "cardamom": 0.50,
    "elaichi": 0.50,
    "nuts": 0.60,
    "badam": 0.60,
    "almond": 0.60,
    "raisins": 0.65,
    "kishmish": 0.65,
}


_SIMPLE_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
_FRACTION_RE = re.compile(r"^(\d+)\s*/\s*(\d+)$")
_MIXED_NUMBER_RE = re.compile(r"^(\d+)\s+(\d+)\s*/\s*(\d+)$")


def parse_number(raw: str) -> Optional[float]:
    cleaned = raw.strip()
    if not cleaned:
        return None
    mixed = _MIXED_NUMBER_RE.match(cleaned)
    if mixed:
        whole, num, den = int(mixed.group(1)), int(mixed.group(2)), int(mixed.group(3))
        if den == 0:
            return None
        return whole + (num / den)
    frac = _FRACTION_RE.match(cleaned)
    if frac:
        num, den = int(frac.group(1)), int(frac.group(2))
        if den == 0:
            return None
        return num / den
    if _SIMPLE_NUMBER_RE.match(cleaned):
        return float(cleaned)
    return None


_WEIGHT_UNITS = frozenset({"g", "gram", "grams", "kg"})
_UNIT_KEYS_BY_LEN = sorted(UNIT_TO_ML.keys(), key=len, reverse=True)


def _match_unit(norm_unit: str) -> Optional[str]:
    if norm_unit in UNIT_TO_ML:
        return norm_unit
    for key in _UNIT_KEYS_BY_LEN:
        if re.search(rf"\b{re.escape(key)}\b", norm_unit):
            return key
    return None


def to_grams_range(
    low_str: str,
    high_str: str,
    unit_str: str,
    ingredient: str,
) -> Optional[tuple[float, float]]:
    low = parse_number(low_str)
    high = parse_number(high_str)
    if low is None or high is None or low < 0 or high < 0 or low > high:
        return None

    norm_unit = unit_str.strip().lower()
    matched_unit = _match_unit(norm_unit)
    if matched_unit is None:
        return None

    if matched_unit in _WEIGHT_UNITS:
        factor = UNIT_TO_ML[matched_unit]
        return round(low * factor, 2), round(high * factor, 2)

    unit_ml = UNIT_TO_ML[matched_unit]

    norm_ing = ingredient.strip().lower()
    density = 1.0
    for key, val in INGREDIENT_DENSITY.items():
        if key in norm_ing:
            density = val
            break

    return round(low * unit_ml * density, 2), round(high * unit_ml * density, 2)


def evaluate(recipe: dict[str, Any], ground_truth: dict[str, Any]) -> dict[str, Any]:
    steps_by_n = {int(s["n"]): s for s in recipe.get("steps", []) if "n" in s}
    entries = ground_truth.get("steps", ground_truth)

    rows: list[dict[str, Any]] = []
    inside_count = 0
    matched_count = 0
    midpoint_errors: list[float] = []

    for key, gt in entries.items():
        if key.startswith("_") or not isinstance(gt, dict):
            continue
        match = re.search(r"(\d+)", key)
        if not match:
            continue
        step_n = int(match.group(1))
        step = steps_by_n.get(step_n)
        actual_g = float(gt["actual_g"])
        ingredient = str(gt["ingredient"])

        qty = step.get("quantity") if step else None
        if not qty:
            rows.append(
                {
                    "step_key": key,
                    "step_n": step_n,
                    "ingredient": ingredient,
                    "estimated": None,
                    "grams_range": None,
                    "actual_g": actual_g,
                    "inside_range": None,
                    "midpoint_error_g": None,
                }
            )
            continue

        grams = to_grams_range(qty["low"], qty["high"], qty["unit"], ingredient)
        est_disp = f"{qty['low']} - {qty['high']} {qty['unit']}"
        if grams is None:
            rows.append(
                {
                    "step_key": key,
                    "step_n": step_n,
                    "ingredient": ingredient,
                    "estimated": est_disp,
                    "grams_range": None,
                    "actual_g": actual_g,
                    "inside_range": None,
                    "midpoint_error_g": None,
                }
            )
            continue

        low_g, high_g = grams
        matched_count += 1
        inside = low_g <= actual_g <= high_g
        if inside:
            inside_count += 1
        midpoint = (low_g + high_g) / 2.0
        err = round(abs(midpoint - actual_g), 2)
        midpoint_errors.append(err)

        rows.append(
            {
                "step_key": key,
                "step_n": step_n,
                "ingredient": ingredient,
                "estimated": est_disp,
                "grams_range": [low_g, high_g],
                "actual_g": actual_g,
                "inside_range": inside,
                "midpoint_error_g": err,
            }
        )

    mae = round(sum(midpoint_errors) / len(midpoint_errors), 2) if midpoint_errors else None
    return {
        "rows": rows,
        "matched_count": matched_count,
        "inside_range_count": inside_count,
        "mean_midpoint_error_g": mae,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Andaaz Se recipe quantities.")
    parser.add_argument("--recipe", required=True, help="Path to generated recipe.json")
    parser.add_argument(
        "--ground-truth",
        default="eval/ground_truth.json",
        help="Path to ground_truth.json",
    )
    args = parser.parse_args()

    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
    report = evaluate(recipe, gt)

    for row in report["rows"]:
        g_str = (
            f"{row['grams_range'][0]:.1f}-{row['grams_range'][1]:.1f}g"
            if row["grams_range"]
            else "N/A"
        )
        print(
            f"Step {row['step_n']} ({row['ingredient']}): "
            f"est={row['estimated']} ({g_str}) | actual={row['actual_g']:.1f}g | "
            f"inside={row['inside_range']} | err={row['midpoint_error_g']}g"
        )

    print(
        f"\nSummary: {report['inside_range_count']}/{report['matched_count']} inside range, "
        f"mean midpoint error = {report['mean_midpoint_error_g']} g"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
