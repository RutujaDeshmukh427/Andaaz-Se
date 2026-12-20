"""Pydantic schemas for recipe validation and API payloads."""

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


Confidence = Literal["low", "medium", "high"]
JobStage = Literal["uploaded", "transcribing", "analyzing", "writing", "done", "failed"]


class Quantity(BaseModel):
    """Calibrated quantity range grounded in Dadi's visual gesture or utensil."""

    low: str = Field(..., min_length=1)
    high: str = Field(..., min_length=1)
    unit: str = Field(..., min_length=1)
    confidence: Confidence
    basis: str = Field(..., min_length=1)

    @field_validator("low", "high", mode="before")
    @classmethod
    def _coerce_numeric_bound(cls, value: Any) -> Any:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        return value


class Step(BaseModel):
    """A single beginner-ready recipe step tied to a video timestamp and frame."""

    n: int = Field(..., ge=1)
    action: str = Field(..., min_length=1)
    dadi_quote: str = Field(..., min_length=1)
    timestamp: float = Field(..., ge=0.0)
    quantity: Optional[Quantity] = None
    dont_move_on_until: str = Field(..., min_length=1)
    reference_frame: str = Field(..., min_length=1)
    what_can_go_wrong: str = Field(..., min_length=1)
    taste_check: Optional[str] = None

    @field_validator("quantity", mode="before")
    @classmethod
    def _drop_empty_quantity(cls, value: Any) -> Any:
        if isinstance(value, dict):
            if value.get("low") is None or value.get("high") is None or not value.get("unit"):
                return None
        return value


class Recipe(BaseModel):
    """Top-level structured recipe output saved to recipes/{sid}/recipe.json."""

    dish: str = Field(..., min_length=1)
    prep_equipment: list[str] = Field(default_factory=list)
    total_active_time: Optional[str] = None
    steps: list[Step] = Field(..., min_length=1)

    @field_validator("prep_equipment")
    @classmethod
    def _strip_empty_equipment(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item and item.strip()]


class TraceEntry(BaseModel):
    """Tool execution event displayed in the UI agent trace panel."""

    tool: str
    summary: str
    timestamp: str


class JobStatusResponse(BaseModel):
    """Response contract for GET /status/{sid}."""

    stage: JobStage
    error: Optional[str] = None
    trace: list[TraceEntry] = Field(default_factory=list)
