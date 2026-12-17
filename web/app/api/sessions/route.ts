import { NextResponse } from "next/server";
import { fetchBackend } from "@/lib/env";

export async function GET() {
  try {
    const backendResp = await fetchBackend("/sessions");
    const data = await backendResp.json().catch(() => ({ sessions: [] }));
    return NextResponse.json(data, { status: backendResp.status });
  } catch (error) {
    const message =
      error instanceof Error
        ? error.message
        : "FastAPI backend is offline";
    return NextResponse.json({ sessions: [], warning: message }, { status: 200 });
  }
}
