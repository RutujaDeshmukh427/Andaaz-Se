export type Confidence = "low" | "medium" | "high";

export interface Quantity {
  low: string;
  high: string;
  unit: string;
  confidence: Confidence;
  basis: string;
}

export interface Step {
  n: number;
  action: string;
  dadi_quote: string;
  timestamp: number;
  quantity?: Quantity;
  dont_move_on_until: string;
  reference_frame: string;
  what_can_go_wrong: string;
  taste_check?: string;
}

export interface Recipe {
  dish: string;
  prep_equipment: string[];
  total_active_time?: string;
  steps: Step[];
}

export interface StepWithMedia extends Step {
  reference_frame_url?: string | null;
}

export interface RecipeResponse extends Omit<Recipe, "steps"> {
  sid: string;
  video_key: string;
  video_url: string;
  steps: StepWithMedia[];
}

export type JobStage =
  | "uploaded"
  | "transcribing"
  | "analyzing"
  | "writing"
  | "done"
  | "failed";

export interface TraceEntry {
  tool: string;
  summary: string;
  timestamp: string;
}

export interface JobStatus {
  stage: JobStage;
  error?: string | null;
  trace: TraceEntry[];
}

export interface SessionSummary {
  sid: string;
  uploaded_at: string;
  size_bytes: number;
  has_recipe: boolean;
  stage?: JobStage;
  recipe_updated_at?: string;
}

export interface GroundTruthEntry {
  ingredient: string;
  actual_g: number;
}

export interface EvalRow {
  stepKey: string;
  stepN: number;
  ingredient: string;
  estimatedRangeDisplay: string;
  estimatedLowG: number | null;
  estimatedHighG: number | null;
  actualG: number;
  insideRange: boolean | null;
  midpointErrorG: number | null;
}

export interface EvalSummary {
  rows: EvalRow[];
  matchedCount: number;
  insideRangeCount: number;
  meanMidpointErrorG: number | null;
  notes?: string;
}
