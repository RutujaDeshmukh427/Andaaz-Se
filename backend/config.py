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
    bedrock_provider: str = "runtime"
    bedrock_api_key: str = ""
    bedrock_mantle_base_url: str = ""
    transcribe_provider: str = "local"
    transcribe_timeout_s: float = 1800.0
    whisper_model: str = "small"
    whisper_prompt: str = (
        "thoda sa, zara sa, ek chutki, ek chammach, katori, ghee, doodh, cheeni, "
        "namak, masale, tadka, bhoon lo."
    )
    whisper_language: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        bedrock_region = os.environ.get("BEDROCK_REGION", "us-east-1").strip() or "us-east-1"
        api_key = (
            os.environ.get("BEDROCK_API_KEY", "").strip()
            or os.environ.get("BEDROCK_MANTLE_API_KEY", "").strip()
            or os.environ.get("API", "").strip()
        )
        raw_bedrock_provider = os.environ.get("BEDROCK_PROVIDER", "").strip().lower()
        if not raw_bedrock_provider:
            bedrock_provider = "mantle" if api_key else "runtime"
        elif raw_bedrock_provider in ("mantle", "runtime"):
            bedrock_provider = raw_bedrock_provider
        else:
            raise ValueError(
                f"Invalid BEDROCK_PROVIDER='{raw_bedrock_provider}'. Expected 'mantle' or 'runtime'."
            )
        mantle_base_url = (
            os.environ.get("BEDROCK_MANTLE_BASE_URL", "").strip().rstrip("/")
            or f"https://bedrock-mantle.{bedrock_region}.api.aws/v1"
        )

        raw_langs = os.environ.get("TRANSCRIBE_LANGUAGES", "hi-IN,mr-IN,en-IN")
        languages = tuple(lang.strip() for lang in raw_langs.split(",") if lang.strip())
        if not languages:
            languages = ("hi-IN", "mr-IN", "en-IN")
        fallback_lang = os.environ.get("TRANSCRIBE_FALLBACK_LANGUAGE", "").strip() or languages[0]
        provider = os.environ.get("TRANSCRIBE_PROVIDER", "local").strip().lower() or "local"
        if provider not in ("local", "aws"):
            raise ValueError(
                f"Invalid TRANSCRIBE_PROVIDER='{provider}'. Expected 'local' or 'aws'."
            )
        raw_timeout = os.environ.get("TRANSCRIBE_TIMEOUT_S", "1800").strip()
        try:
            timeout_s = max(10.0, float(raw_timeout))
        except ValueError:
            timeout_s = 1800.0
        default_prompt = (
            "thoda sa, zara sa, ek chutki, ek chammach, katori, ghee, doodh, cheeni, "
            "namak, masale, tadka, bhoon lo."
        )
        default_vision = (
            "qwen.qwen3-vl-235b-a22b-instruct"
            if bedrock_provider == "mantle"
            else "us.amazon.nova-pro-v1:0"
        )
        default_agent = (
            "qwen.qwen3-next-80b-a3b-instruct"
            if bedrock_provider == "mantle"
            else "us.amazon.nova-pro-v1:0"
        )
        return cls(
            aws_region=os.environ.get("AWS_REGION", "ap-south-1"),
            bedrock_region=bedrock_region,
            s3_bucket=os.environ.get("S3_BUCKET", "").strip(),
            vision_model_id=os.environ.get("VISION_MODEL_ID", "").strip() or default_vision,
            agent_model_id=os.environ.get("AGENT_MODEL_ID", "").strip() or default_agent,
            frontend_origin=os.environ.get("FRONTEND_ORIGIN", "http://localhost:3000"),
            video_cache_dir=Path(os.environ.get("VIDEO_CACHE_DIR", "/tmp/andaaz")),
            transcribe_languages=languages,
            transcribe_fallback_language=fallback_lang,
            bedrock_provider=bedrock_provider,
            bedrock_api_key=api_key,
            bedrock_mantle_base_url=mantle_base_url,
            transcribe_provider=provider,
            transcribe_timeout_s=timeout_s,
            whisper_model=os.environ.get("WHISPER_MODEL", "small").strip() or "small",
            whisper_prompt=os.environ.get("WHISPER_PROMPT", default_prompt).strip(),
            whisper_language=os.environ.get("WHISPER_LANGUAGE", "").strip(),
        )

    def require_bucket(self) -> str:
        """Return the configured S3 bucket or raise a clear configuration error."""
        if not self.s3_bucket:
            raise ValueError(
                "S3_BUCKET is not set. Configure S3_BUCKET in .env or environment variables."
            )
        return self.s3_bucket

    def require_bedrock_api_key(self) -> str:
        """Return the configured Bedrock Mantle API key or raise a clear configuration error."""
        if not self.bedrock_api_key:
            raise ValueError(
                "BEDROCK_API_KEY is not set. Configure BEDROCK_API_KEY (or API) in .env "
                "when using BEDROCK_PROVIDER=mantle."
            )
        return self.bedrock_api_key


settings = Settings.from_env()
