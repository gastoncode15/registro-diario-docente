from datetime import date as Date

from pydantic import BaseModel, ConfigDict, Field


class ClassCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    group: str
    hours: int = Field(ge=0)
    date: Date
    class_taught: bool = True
    description: str


class ClassUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    group: str | None = None
    hours: int | None = Field(default=None, ge=0)
    date: Date | None = None
    class_taught: bool | None = None
    description: str | None = None


class ClassResponse(BaseModel):
    class_id: int
    group: str
    hours: int
    date: Date
    class_taught: bool
    description: str
