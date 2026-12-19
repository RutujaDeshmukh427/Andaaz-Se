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

export async function createPresignedUploadUrl(
  sid: string,
  expiresInSeconds = 900
): Promise<{ uploadUrl: string; key: string }> {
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
  const bucket = getS3Bucket();
  const command = new GetObjectCommand({
    Bucket: bucket,
    Key: key,
  });
  return getSignedUrl(getClient(), command, {
    expiresIn: expiresInSeconds,
  });
}
