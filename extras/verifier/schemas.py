"""Contract between the deterministic risk calculator, the LLM agent and the verifier (SPEC v1 section 4).

The LLM never produces probabilities: `Explanation` has no free probability field. Every number it quotes is a
`Claim` that the verifier checks against the `RiskReport`, and numbers in prose are checked as well.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Decision(str, Enum):
    CONTINUE = "continue"
    PAUSE = "pause"
    STOP = "stop"


class Thresholds(BaseModel):
    model_config = ConfigDict(frozen=True)
    r_continue: float = 0.20
    r_stop: float = 0.50
    delta: float = 0.10


class ServiceRisk(BaseModel):
    model_config = ConfigDict(frozen=True)
    service: str
    P: float = Field(ge=0.0, le=1.0)  # eq. (3) failure probability at s_peak
    q: float = Field(ge=0.0, le=1.0)  # eq. (1) posterior mean (own risk)


class RiskReport(BaseModel):
    """Output of the deterministic risk calculator. The only source of probabilities."""

    model_config = ConfigDict(frozen=True)
    updated_service: str
    s_peak: float
    R: float = Field(ge=0.0, le=1.0)  # eq. (6)
    m: float | None  # eq. (5); None when collapsed (m = -inf)
    s_star: float = Field(ge=0.0)  # D4 headroom
    collapsed: bool
    n_windows: int = Field(ge=0)
    round: int = Field(ge=0, default=0)
    thresholds: Thresholds = Thresholds()
    services: list[ServiceRisk]

    @model_validator(mode="after")
    def _consistent(self):
        names = [s.service for s in self.services]
        if len(set(names)) != len(names):
            raise ValueError("duplicate service in report")
        if self.updated_service not in names:
            raise ValueError("updated_service missing from services")
        if self.collapsed != (self.m is None):
            raise ValueError("m must be None exactly when collapsed")
        return self

    def by_name(self) -> dict[str, ServiceRisk]:
        return {s.service: s for s in self.services}


ClaimKind = Literal["P", "q", "R", "m", "s_star"]


class Claim(BaseModel):
    """One number the explanation quotes. P and q name a service; R, m, s_star do not."""

    model_config = ConfigDict(frozen=True)
    kind: ClaimKind
    service: str | None = None
    value: float | None  # None only for m when collapsed

    @model_validator(mode="after")
    def _shape(self):
        if self.kind in ("P", "q") and self.service is None:
            raise ValueError(f"claim {self.kind} needs a service")
        if self.kind in ("R", "m", "s_star") and self.service is not None:
            raise ValueError(f"claim {self.kind} must not name a service")
        if self.value is None and self.kind != "m":
            raise ValueError("only m may be null")
        return self


class Explanation(BaseModel):
    """What the LLM must return (validated by Pydantic AI). No free probability fields."""

    model_config = ConfigDict(frozen=True)
    decision: Decision
    summary: str = Field(min_length=1, max_length=1500)
    services_mentioned: list[str] = []
    claims: list[Claim] = []


class VerifyResult(BaseModel):
    ok: bool
    errors: list[str] = []


class AttemptLog(BaseModel):
    """Every prompt and response is logged (spec section 4). `source` is 'llm' or 'fallback'."""

    attempt: int
    source: Literal["llm", "fallback"]
    feedback: str | None = None
    explanation: Explanation | None = None
    result: VerifyResult
