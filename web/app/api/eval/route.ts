import fs from "fs";
import path from "path";
import { NextRequest, NextResponse } from "next/server";
import type { GroundTruthEntry } from "@/lib/types";

interface GroundTruthFile {
  _meta?: {
    sid?: string;
    source_video?: string;
    notes?: string;
  };
  steps?: Record<string, GroundTruthEntry>;
  [key: string]: unknown;
}

export async function GET(request: NextRequest) {
  try {
    const gtPath = path.resolve(process.cwd(), "..", "eval", "ground_truth.json");
    if (!fs.existsSync(gtPath)) {
      return NextResponse.json({ groundTruth: {}, notes: null });
    }
    const raw = JSON.parse(fs.readFileSync(gtPath, "utf-8")) as GroundTruthFile;
    const requestedSid = request.nextUrl.searchParams.get("sid")?.trim() ?? "";
    const metaSid = raw._meta?.sid?.trim() ?? "";

    // Only apply weighed ground truth when it belongs to the requested session.
    if (requestedSid && metaSid !== requestedSid) {
      return NextResponse.json({ groundTruth: {}, notes: null });
    }

    const notes = raw._meta?.notes ?? null;

    if (raw.steps && typeof raw.steps === "object") {
      return NextResponse.json({ groundTruth: raw.steps, notes });
    }

    const flat: Record<string, GroundTruthEntry> = {};
    for (const [k, v] of Object.entries(raw)) {
      if (k.startsWith("_")) continue;
      if (
        v &&
        typeof v === "object" &&
        "ingredient" in v &&
        "actual_g" in v
      ) {
        flat[k] = v as GroundTruthEntry;
      }
    }
    return NextResponse.json({ groundTruth: flat, notes });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Failed to read eval/ground_truth.json";
    return NextResponse.json({ groundTruth: {}, error: message }, { status: 500 });
  }
}
