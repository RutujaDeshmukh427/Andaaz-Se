import type { EvalRow, EvalSummary, GroundTruthEntry, Recipe } from "@/lib/types";

const UNIT_ML: Record<string, number> = {
  g: 1.0,
  gram: 1.0,
  grams: 1.0,
  kg: 1000.0,
  ml: 1.0,
  l: 1000.0,
  liter: 1000.0,
  tsp: 5.0,
  teaspoon: 5.0,
  teaspoons: 5.0,
  chammach: 5.0,
  tbsp: 15.0,
  tablespoon: 15.0,
  tablespoons: 15.0,
  katori: 150.0,
  bowl: 150.0,
  cup: 240.0,
  cups: 240.0,
  pinch: 0.7,
  chutki: 0.7,
  handful: 25.0,
  mutthi: 25.0,
};

const INGREDIENT_DENSITY: Record<string, number> = {
  ghee: 0.91,
  milk: 1.03,
  doodh: 1.03,
  sugar: 0.85,
  cheeni: 0.85,
  carrot: 0.55,
  carrots: 0.55,
  gajar: 0.55,
  khoya: 0.95,
  mawa: 0.95,
  cardamom: 0.5,
  elaichi: 0.5,
  nuts: 0.6,
  badam: 0.6,
  almond: 0.6,
  raisins: 0.65,
  kishmish: 0.65,
};

const SIMPLE_NUMBER_RE = /^\d+(?:\.\d+)?$/;
const FRACTION_RE = /^(\d+)\s*\/\s*(\d+)$/;
const MIXED_NUMBER_RE = /^(\d+)\s+(\d+)\s*\/\s*(\d+)$/;

function parseBound(raw: string): number | null {
  const cleaned = raw.trim();
  if (!cleaned) return null;

  const mixed = cleaned.match(MIXED_NUMBER_RE);
  if (mixed) {
    const whole = Number(mixed[1]);
    const num = Number(mixed[2]);
    const den = Number(mixed[3]);
    if (!Number.isFinite(whole) || !Number.isFinite(num) || !Number.isFinite(den) || den === 0) {
      return null;
    }
    return whole + num / den;
  }

  const frac = cleaned.match(FRACTION_RE);
  if (frac) {
    const num = Number(frac[1]);
    const den = Number(frac[2]);
    if (!Number.isFinite(num) || !Number.isFinite(den) || den === 0) {
      return null;
    }
    return num / den;
  }

  if (SIMPLE_NUMBER_RE.test(cleaned)) {
    const parsed = Number(cleaned);
    return Number.isFinite(parsed) ? parsed : null;
  }

  return null;
}

const WEIGHT_UNITS = new Set(["g", "gram", "grams", "kg"]);
const UNIT_KEYS_BY_LEN = Object.keys(UNIT_ML).sort((a, b) => b.length - a.length);

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function matchUnit(normUnit: string): string | null {
  if (normUnit in UNIT_ML) return normUnit;
  for (const key of UNIT_KEYS_BY_LEN) {
    if (new RegExp(`\\b${escapeRegex(key)}\\b`).test(normUnit)) {
      return key;
    }
  }
  return null;
}

export function quantityToGrams(
  lowStr: string,
  highStr: string,
  unitStr: string,
  ingredient: string
): [number, number] | null {
  const low = parseBound(lowStr);
  const high = parseBound(highStr);
  if (low === null || high === null || low < 0 || high < 0 || low > high) {
    return null;
  }

  const normUnit = unitStr.trim().toLowerCase();
  const matchedUnit = matchUnit(normUnit);
  if (!matchedUnit) return null;

  if (WEIGHT_UNITS.has(matchedUnit)) {
    const factor = UNIT_ML[matchedUnit];
    return [Number((low * factor).toFixed(1)), Number((high * factor).toFixed(1))];
  }

  const unitFactor = UNIT_ML[matchedUnit];

  const normIng = ingredient.trim().toLowerCase();
  let density = 1.0;
  for (const [key, val] of Object.entries(INGREDIENT_DENSITY)) {
    if (normIng.includes(key)) {
      density = val;
      break;
    }
  }

  return [
    Number((low * unitFactor * density).toFixed(1)),
    Number((high * unitFactor * density).toFixed(1)),
  ];
}

export function evaluateRecipeAgainstGroundTruth(
  recipe: Recipe,
  groundTruth: Record<string, GroundTruthEntry>,
  notes?: string
): EvalSummary {
  const rows: EvalRow[] = [];
  let matchedCount = 0;
  let insideRangeCount = 0;
  const midpointErrors: number[] = [];

  for (const [stepKey, gt] of Object.entries(groundTruth)) {
    const match = stepKey.match(/(\d+)/);
    if (!match) continue;
    const stepN = Number(match[1]);
    const step = recipe.steps.find((item) => item.n === stepN);

    if (!step || !step.quantity) {
      rows.push({
        stepKey,
        stepN,
        ingredient: gt.ingredient,
        estimatedRangeDisplay: "Missing step quantity",
        estimatedLowG: null,
        estimatedHighG: null,
        actualG: gt.actual_g,
        insideRange: null,
        midpointErrorG: null,
      });
      continue;
    }

    const display = `${step.quantity.low} - ${step.quantity.high} ${step.quantity.unit}`;
    const grams = quantityToGrams(
      step.quantity.low,
      step.quantity.high,
      step.quantity.unit,
      gt.ingredient
    );

    if (!grams) {
      rows.push({
        stepKey,
        stepN,
        ingredient: gt.ingredient,
        estimatedRangeDisplay: display,
        estimatedLowG: null,
        estimatedHighG: null,
        actualG: gt.actual_g,
        insideRange: null,
        midpointErrorG: null,
      });
      continue;
    }

    matchedCount += 1;
    const [lowG, highG] = grams;
    const inside = gt.actual_g >= lowG && gt.actual_g <= highG;
    if (inside) insideRangeCount += 1;
    const midpoint = (lowG + highG) / 2;
    const err = Number(Math.abs(midpoint - gt.actual_g).toFixed(1));
    midpointErrors.push(err);

    rows.push({
      stepKey,
      stepN,
      ingredient: gt.ingredient,
      estimatedRangeDisplay: display,
      estimatedLowG: lowG,
      estimatedHighG: highG,
      actualG: gt.actual_g,
      insideRange: inside,
      midpointErrorG: err,
    });
  }

  const meanMidpointErrorG =
    midpointErrors.length > 0
      ? Number(
          (
            midpointErrors.reduce((acc, val) => acc + val, 0) /
            midpointErrors.length
          ).toFixed(1)
        )
      : null;

  return {
    rows,
    matchedCount,
    insideRangeCount,
    meanMidpointErrorG,
    notes,
  };
}
