"""Environment configuration for the Andaaz Se backend."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

# Load root .env and backend/.env if present without overriding explicit env vars
_ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT_DIR / ".env", override=False)
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    aws_region: str
    bedrock_region: str
    s3_bucket: str
    vision_model_id: str
    agent_model_id: str
    frontend_origin: str
    video_cache_dir: Path
    transcribe_languages: tuple[str, ...]
    transcribe_fallback_language: str
    whisper_model: str = "small"

    @classmethod
    def from_env(cls) -> "Settings":
        raw_langs = os.environ.get("TRANSCRIBE_LANGUAGES", "hi-IN,mr-IN,en-IN")
        languages = tuple(lang.strip() for lang in raw_langs.split(",") if lang.strip())
        if not languages:
            languages = ("hi-IN", "mr-IN", "en-IN")
        fallback_lang = os.environ.get("TRANSCRIBE_FALLBACK_LANGUAGE", "").strip() or languages[0]
        return cls(
            aws_region=os.environ.get("AWS_REGION", "ap-south-1"),
            bedrock_region=os.environ.get("BEDROCK_REGION", "us-east-1"),
            s3_bucket=os.environ.get("S3_BUCKET", "").strip(),
            vision_model_id=os.environ.get("VISION_MODEL_ID", "us.amazon.nova-pro-v1:0"),
            agent_model_id=os.environ.get(
                "AGENT_MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
            ),
            frontend_origin=os.environ.get("FRONTEND_ORIGIN", "http://localhost:3000"),
            video_cache_dir=Path(os.environ.get("VIDEO_CACHE_DIR", "/tmp/andaaz")),
            transcribe_languages=languages,
            transcribe_fallback_language=fallback_lang,
            whisper_model=os.environ.get("WHISPER_MODEL", "small").strip() or "small",
        )

    def require_bucket(self) -> str:
        """Return the configured S3 bucket or raise a clear configuration error."""
        if not self.s3_bucket:
            raise ValueError(
                "S3_BUCKET is not set. Configure S3_BUCKET in .env or environment variables."
            )
        return self.s3_bucket


settings = Settings.from_env()
