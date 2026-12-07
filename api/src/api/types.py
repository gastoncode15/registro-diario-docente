from datetime import date as Date

from pydantic import BaseModel, ConfigDict, Field


class ClassCreate(BaseModel):
    subject: str
    group_id: int
    hours: int = Field(ge=0)
    date: Date
    class_taught: bool
    description: str


class ClassUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str | None = None
    group_id: int | None = None
    hours: int | None = Field(default=None, ge=0)
    date: Date | None = None
    class_taught: bool | None = None
    description: str | None = None


class ClassResponse(BaseModel):
    class_id: int
    subject: str
    group_id: int
    hours: int
    date: Date
    class_taught: bool
    description: str
