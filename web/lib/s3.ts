import { GetObjectCommand, PutObjectCommand, S3Client } from "@aws-sdk/client-s3";
import { getSignedUrl } from "@aws-sdk/s3-request-presigner";
import { getAwsRegion, getS3Bucket } from "@/lib/env";

let cachedClient: S3Client | null = null;
let cachedRegion = "";

function getClient(): S3Client {
  const region = getAwsRegion();
  if (!cachedClient || cachedRegion !== region) {
    cachedClient = new S3Client({
      region,
      // Prevent SDK v3 from embedding an empty-body CRC32 checksum into presigned PUT URLs
      requestChecksumCalculation: "WHEN_REQUIRED",
      responseChecksumValidation: "WHEN_REQUIRED",
    });
    cachedRegion = region;
  }
  return cachedClient;
}

export const SID_RE = /^[a-zA-Z0-9_-]{1,64}$/;

export function isValidSid(sid: string): boolean {
  return SID_RE.test(sid);
}

export async function createPresignedUploadUrl(
  sid: string,
  expiresInSeconds = 900
): Promise<{ uploadUrl: string; key: string }> {
  if (!isValidSid(sid)) {
    throw new Error("Invalid session ID format.");
  }
  const bucket = getS3Bucket();
  const key = `videos/${sid}/raw.mp4`;
  const command = new PutObjectCommand({
    Bucket: bucket,
    Key: key,
    ContentType: "video/mp4",
  });
  const uploadUrl = await getSignedUrl(getClient(), command, {
    expiresIn: expiresInSeconds,
  });
  return { uploadUrl, key };
}

export async function createPresignedGetUrl(
  key: string,
  expiresInSeconds = 3600
): Promise<string> {
  if (!key || key.includes("..") || key.startsWith("/")) {
    throw new Error("Invalid S3 object key.");
  }
  const bucket = getS3Bucket();
  const command = new GetObjectCommand({
    Bucket: bucket,
    Key: key,
  });
  return getSignedUrl(getClient(), command, {
    expiresIn: expiresInSeconds,
  });
}
