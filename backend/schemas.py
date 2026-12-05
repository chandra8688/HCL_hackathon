"""Pydantic schemas for FastAPI request and response payloads."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str


class TelemetryIngestRequest(BaseModel):
    shipment_id: str
    source: str = Field(default="S1", pattern="^(S1|S2)$")
    sensor_id: Optional[str] = None
    measurement_ts_utc: str
    recorded_ts_utc: Optional[str] = None
    temp_c: Optional[float] = None
    humidity_pct: Optional[float] = None
    ambient_c: Optional[float] = None
    compressor_util_pct: Optional[float] = None
    door_open: Optional[int] = Field(default=0, ge=0, le=1)
    refrigeration_status: Optional[str] = "Running"
    speed_kmph: Optional[float] = None
    shipment_status: Optional[str] = "In Transit"
    simulation_run_id: str = "live"


class AlertActionRequest(BaseModel):
    notes: str = ""
    timestamp_utc: Optional[str] = None


class AssignAlertRequest(BaseModel):
    assignee: str
    notes: str = ""
    timestamp_utc: Optional[str] = None


class CorrectiveActionRequest(BaseModel):
    corrective_action: str
    notes: str = ""
    timestamp_utc: Optional[str] = None


class ResolveAlertRequest(BaseModel):
    notes: str = ""
    corrective_action: str = ""
    timestamp_utc: Optional[str] = None


class SimulationStartRequest(BaseModel):
    scenario: str = "SH1045 (Predictive + Fault + S2 Missing)"
    playback_speed: float = Field(default=1.0, ge=0.25, le=20.0)


class SimulationStepRequest(BaseModel):
    steps: int = Field(default=1, ge=1, le=50)
