import { NextRequest, NextResponse } from "next/server";
import { fetchBackend } from "@/lib/env";
import { isValidSid } from "@/lib/s3";

export async function POST(request: NextRequest) {
  try {
    const body = (await request.json().catch(() => ({}))) as {
      sid?: string;
      force?: boolean;
    };
    const sid = body.sid ?? request.nextUrl.searchParams.get("sid");
    if (!sid) {
      return NextResponse.json({ error: "Missing session ID (sid)." }, { status: 400 });
    }
    if (!isValidSid(sid)) {
      return NextResponse.json({ error: "Invalid session ID format." }, { status: 400 });
    }
    const force = body.force || request.nextUrl.searchParams.get("force") === "1";
    const query = force ? "?force=1" : "";

    const backendResp = await fetchBackend(
      `/process/${encodeURIComponent(sid)}${query}`,
      { method: "POST" }
    );
    const data = await backendResp.json().catch(() => ({}));
    return NextResponse.json(data, { status: backendResp.status });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Failed to start backend processing";
    return NextResponse.json({ error: message }, { status: 502 });
  }
}
