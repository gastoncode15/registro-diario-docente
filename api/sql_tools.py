"""Persistencia SQL para el registro de clases."""

import os
from datetime import date as Date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import CheckConstraint, func
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.exc import ArgumentError
from sqlmodel import Field, Session, SQLModel, create_engine, select


DOTENV_PATH = Path(__file__).resolve().parent.parent / ".env"


class ClassNotFoundError(LookupError):
    """Se lanza cuando el identificador de clase no existe."""


class ClassRecord(SQLModel, table=True):
    __tablename__ = "classes"
    __table_args__ = (
        CheckConstraint("hours >= 0", name="ck_classes_hours_nonnegative"),
    )

    class_id: int | None = Field(default=None, primary_key=True)
    subject: str
    group: str = Field(index=True)
    hours: int = Field(ge=0)
    date: Date
    class_taught: bool
    description: str


_engine: Engine | None = None


def _get_database_url() -> URL:
    """Lee la URL de entorno y configura PostgreSQL/SSL para el pooler."""
    load_dotenv(dotenv_path=DOTENV_PATH)
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("Falta configurar DATABASE_URL en el entorno.")

    if database_url.startswith("postgres://"):
        database_url = "postgresql://" + database_url.removeprefix("postgres://")

    try:
        url = make_url(database_url)
    except ArgumentError:
        raise ValueError("DATABASE_URL no contiene una URL válida.") from None

    if url.drivername not in {"postgresql", "postgresql+psycopg"}:
        raise ValueError("DATABASE_URL debe apuntar a PostgreSQL mediante psycopg.")

    url = url.set(drivername="postgresql+psycopg")
    query = dict(url.query)
    query["sslmode"] = "require"
    return url.set(query=query)


def get_engine() -> Engine:
    """Devuelve el motor SQL compartido por la aplicación."""
    global _engine
    if _engine is None:
        _engine = create_engine(
            _get_database_url(),
            pool_pre_ping=True,
            pool_size=2,
            max_overflow=0,
            connect_args={"prepare_threshold": None},
        )
    return _engine


def initialize_database() -> None:
    """Crea las tablas que falten sin modificar ni borrar las existentes."""
    SQLModel.metadata.create_all(get_engine())


def close_database() -> None:
    """Libera el pool de conexiones al cerrar la aplicación."""
    global _engine
    if _engine is not None:
        _engine.dispose()
        _engine = None


def _class_to_dict(class_record: ClassRecord) -> dict[str, Any]:
    return {
        "class_id": class_record.class_id,
        "subject": class_record.subject,
        "group": class_record.group,
        "hours": class_record.hours,
        "date": class_record.date,
        "class_taught": class_record.class_taught,
        "description": class_record.description,
    }


def create_class(class_data: dict[str, Any]) -> dict[str, Any]:
    """Crea una clase y devuelve el identificador asignado por PostgreSQL."""
    new_class = ClassRecord(
        **{key: value for key, value in class_data.items() if key != "class_id"}
    )
    with Session(get_engine()) as session:
        session.add(new_class)
        session.commit()
        session.refresh(new_class)
        return _class_to_dict(new_class)


def update_class(class_id: int, updates: dict[str, Any]) -> dict[str, Any]:
    """Actualiza los campos provistos de una clase, o falla si no existe."""
    with Session(get_engine()) as session:
        class_record = session.get(ClassRecord, class_id)
        if class_record is None:
            raise ClassNotFoundError(f"No existe la clase con ID {class_id}")

        for key, value in updates.items():
            if key != "class_id" and value is not None:
                setattr(class_record, key, value)

        session.add(class_record)
        session.commit()
        session.refresh(class_record)
        return _class_to_dict(class_record)


def delete_class(class_id: int) -> dict[str, Any]:
    """Elimina una clase existente y devuelve el registro eliminado."""
    with Session(get_engine()) as session:
        class_record = session.get(ClassRecord, class_id)
        if class_record is None:
            raise ClassNotFoundError(f"No existe la clase con ID {class_id}")

        deleted_class = _class_to_dict(class_record)
        session.delete(class_record)
        session.commit()
        return deleted_class


def get_classes_by_group(group: str) -> list[dict[str, Any]]:
    """Devuelve las clases del grupo indicado, ordenadas por identificador."""
    with Session(get_engine()) as session:
        statement = (
            select(ClassRecord)
            .where(ClassRecord.group == group)
            .order_by(ClassRecord.class_id)
        )
        return [_class_to_dict(class_record) for class_record in session.exec(statement)]


def get_groups() -> list[str]:
    """Devuelve grupos no vacíos, sin duplicados y ordenados."""
    normalized_group = func.trim(ClassRecord.group)
    statement = (
        select(normalized_group)
        .where(normalized_group != "")
        .distinct()
        .order_by(normalized_group)
    )
    with Session(get_engine()) as session:
        return list(session.exec(statement))