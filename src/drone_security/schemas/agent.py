"""LangChain historical analyst request, citation, and response schemas."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from drone_security.schemas.vision import CertaintyStatus


class EvidenceCitation(BaseModel):
    """Verifiable frame reference supporting an analyst statement."""

    model_config = ConfigDict(str_strip_whitespace=True)

    frame_id: str = Field(..., min_length=1)
    property_id: str = Field(..., min_length=1)
    drone_id: str = Field(..., min_length=1)
    timestamp: datetime
    certainty_status: CertaintyStatus
    excerpt: str = Field(..., min_length=1)

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class AgentQueryRequest(BaseModel):
    """Natural-language historical investigation query scoped by property/drone/time."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=1)
    property_id: str | None = None
    drone_id: str | None = None
    session_id: str | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None

    @field_validator("start_time", "end_time")
    @classmethod
    def ensure_utc_optional(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_time_window(self) -> AgentQueryRequest:
        if self.start_time is not None and self.end_time is not None:
            if self.start_time > self.end_time:
                raise ValueError("AgentQueryRequest requires start_time <= end_time.")
        return self


class AgentResponse(BaseModel):
    """Grounded historical analyst answer with verifiable evidence citations."""

    model_config = ConfigDict(str_strip_whitespace=True)

    answer: str = Field(..., min_length=1)
    citations: list[EvidenceCitation] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    provider_mode: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
