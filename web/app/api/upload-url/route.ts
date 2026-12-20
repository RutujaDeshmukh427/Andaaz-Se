import { randomUUID } from "crypto";
import { NextResponse } from "next/server";
import { createPresignedUploadUrl } from "@/lib/s3";

export async function POST() {
  try {
    const sid = `dadi-${Date.now().toString(36)}-${randomUUID().slice(0, 6)}`;
    const { uploadUrl, key } = await createPresignedUploadUrl(sid);
    return NextResponse.json({ sid, uploadUrl, key });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Failed to generate S3 upload URL";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
