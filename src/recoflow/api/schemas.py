"""Shared HTTP and Kafka event contracts."""

from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class InteractionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    event_id: UUID = Field(default_factory=uuid4)
    user_id: str = Field(pattern=r"^user_[0-9a-f]{16}$")
    item_id: int = Field(gt=0)
    event_type: Literal["view", "like", "review"] = "view"
    occurred_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def no_future_events(self):
        if self.occurred_at > datetime.now(UTC) + timedelta(minutes=5):
            raise ValueError("occurred_at is more than five minutes in the future")
        return self


class ItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    item_id: int
    parent_asin: str
    domain: str
    title: str


class HistoryResponse(BaseModel):
    event_id: str
    item: ItemResponse
    occurred_at_ms: int
    event_type: str
    source: str


class RecommendedItem(ItemResponse):
    score: float


class RecommendationResponse(BaseModel):
    user_id: str
    model: str
    domain: str | None
    items: list[RecommendedItem]
    history_length: int
    latency_ms: float


class EventResponse(BaseModel):
    event_id: str
    status: Literal["recorded", "queued", "duplicate"]
