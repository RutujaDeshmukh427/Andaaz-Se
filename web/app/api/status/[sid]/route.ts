import { NextRequest, NextResponse } from "next/server";
import { fetchBackend } from "@/lib/env";

export async function GET(
  _request: NextRequest,
  context: { params: Promise<{ sid: string }> }
) {
  try {
    const { sid } = await context.params;
    const backendResp = await fetchBackend(`/status/${encodeURIComponent(sid)}`);
    const data = await backendResp.json().catch(() => ({}));
    return NextResponse.json(data, { status: backendResp.status });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Unable to reach backend status service";
    return NextResponse.json({ error: message }, { status: 502 });
  }
}
