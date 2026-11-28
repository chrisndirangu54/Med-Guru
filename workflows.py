"""Deterministic source preservation and fictional shift eligibility."""
import re
from datetime import datetime, timedelta
from typing import Literal
from pydantic import BaseModel, Field, model_validator

def soap_draft(source: str) -> dict:
    """Only move explicitly labelled verbatim text; never infer a section."""
    sections = {k: [] for k in ("subjective", "objective", "assessment", "plan")}
    unclassified = []
    label = re.compile(r"^\s*(subjective|objective|assessment|plan|S|O|A|P)\s*:", re.I)
    mapping = {"s": "subjective", "o": "objective", "a": "assessment", "p": "plan"}
    for line in source.splitlines():
        if not line.strip():
            continue
        match = label.match(line)
        if match:
            key = match.group(1).lower()
            value = line[match.end():].strip()
            if value:
                sections[mapping.get(key, key)].append(value)
        else:
            unclassified.append(line)
    return {"sections": sections, "unclassified": unclassified,
            "missing_sections": [key for key, value in sections.items() if not value],
            "warning": "Extractive draft only. Missing sections are not clinical findings; clinician must classify unassigned text."}

class TimeWindow(BaseModel):
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def valid(self):
        if self.start.utcoffset() is None or self.end.utcoffset() is None:
            raise ValueError("Times must include a UTC offset")
        if self.end <= self.start:
            raise ValueError("End must be after start")
        return self

class RotaCandidate(BaseModel):
    staff_id: str = Field(min_length=1, max_length=100)
    qualifications: list[str] = Field(default_factory=list)
    schedule_complete: bool = False
    availability: list[TimeWindow] = Field(default_factory=list)
    assigned_shifts: list[TimeWindow] = Field(default_factory=list)

class TimedShiftRequest(BaseModel):
    fictional_data: Literal[True]
    required_qualification: str = Field(min_length=1)
    shift: TimeWindow
    minimum_rest_hours: float = Field(ge=0, le=48, allow_inf_nan=False)
    candidates: list[RotaCandidate] = Field(max_length=200)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({s.staff_id for s in self.candidates}) != len(self.candidates):
            raise ValueError("Duplicate staff identifiers")
        return self

def timed_replacements(data: TimedShiftRequest) -> dict:
    shift = data.shift
    rest = timedelta(hours=data.minimum_rest_hours)
    eligible, excluded = [], []
    for s in data.candidates:
        reasons = []
        if data.required_qualification not in s.qualifications:
            reasons.append("Required qualification not verified")
        if not s.schedule_complete:
            reasons.append("Schedule coverage not confirmed")
        if not any(w.start <= shift.start and w.end >= shift.end for w in s.availability):
            reasons.append("No confirmed availability covering entire shift")
        for w in s.assigned_shifts:
            if w.start < shift.end and shift.start < w.end:
                reasons.append("Existing shift overlaps")
            elif w.end <= shift.start and shift.start - w.end < rest:
                reasons.append("Insufficient rest before proposed shift")
            elif w.start >= shift.end and w.start - shift.end < rest:
                reasons.append("Insufficient rest after proposed shift")
        entry = {"staff_id": s.staff_id, "reasons": sorted(set(reasons))}
        (excluded if reasons else eligible).append(entry)
    return {"eligible": sorted(eligible, key=lambda x: x["staff_id"]),
            "excluded": excluded, "status": "pending_duty_manager_review",
            "minimum_rest_hours": data.minimum_rest_hours,
            "warning": "Fictional schedule and user-supplied rest policy only; no real assignment. Confirm full roster, credentials and hospital rules."}
