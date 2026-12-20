import { NextRequest, NextResponse } from "next/server";
import { fetchBackend } from "@/lib/env";
import { createPresignedGetUrl, isValidSid } from "@/lib/s3";
import type { Recipe, RecipeResponse, StepWithMedia } from "@/lib/types";

export async function GET(
  _request: NextRequest,
  context: { params: Promise<{ sid: string }> }
) {
  try {
    const { sid } = await context.params;
    if (!isValidSid(sid)) {
      return NextResponse.json({ error: "Invalid session ID format." }, { status: 400 });
    }
    const backendResp = await fetchBackend(`/recipe/${encodeURIComponent(sid)}`);

    if (!backendResp.ok) {
      const errData = await backendResp.json().catch(() => ({}));
      return NextResponse.json(errData, { status: backendResp.status });
    }

    const recipe = (await backendResp.json()) as Recipe;
    const videoKey = `videos/${sid}/raw.mp4`;
    const videoUrl = await createPresignedGetUrl(videoKey);
    const framePrefix = `frames/${sid}/`;

    const stepsWithMedia: StepWithMedia[] = await Promise.all(
      (recipe.steps ?? []).map(async (step) => {
        if (
          !step.reference_frame ||
          !step.reference_frame.startsWith(framePrefix) ||
          step.reference_frame.includes("..")
        ) {
          return { ...step, reference_frame_url: null };
        }
        try {
          const url = await createPresignedGetUrl(step.reference_frame);
          return { ...step, reference_frame_url: url };
        } catch {
          return { ...step, reference_frame_url: null };
        }
      })
    );

    const payload: RecipeResponse = {
      ...recipe,
      sid,
      video_key: videoKey,
      video_url: videoUrl,
      steps: stepsWithMedia,
    };
    return NextResponse.json(payload);
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Failed to load recipe media URLs";
    return NextResponse.json({ error: message }, { status: 502 });
  }
}
