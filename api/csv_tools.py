"""Persistencia CSV para el registro de clases."""

import csv
import os
from pathlib import Path
from typing import Any


FIELDNAMES = ["class_id", "subject", "group", "hours", "date", "class_taught", "description"]
CSV_PATH = Path(__file__).resolve().parent.parent / "clases.csv"


class ClassNotFoundError(LookupError):
	"""Se lanza cuando el identificador de clase no existe."""


def read_classes() -> list[dict[str, Any]]:
	"""Lee las clases del CSV y normaliza sus campos tipados."""
	if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
		return []

	with CSV_PATH.open("r", newline="", encoding="utf-8") as csv_file:
		reader = csv.DictReader(csv_file)
		# `description` es opcional al leer CSV previos para mantener compatibilidad;
		# al guardarlos se escribirá ya la nueva columna.
		missing = (set(FIELDNAMES) - {"description"}) - set(reader.fieldnames or [])
		if missing:
			raise ValueError(f"Faltan columnas requeridas en clases.csv: {', '.join(sorted(missing))}")

		classes = []
		for row in reader:
			taught_value = (row["class_taught"] or "").strip().lower()
			if taught_value not in {"true", "false", "1", "0", "yes", "no"}:
				raise ValueError(f"Valor class_taught inválido para la clase {row['class_id']}")
			classes.append(
				{
					"class_id": int(row["class_id"]),
					"subject": row["subject"],
					"group": row["group"],
					"hours": int(row["hours"]),
					"date": row["date"],
					"class_taught": taught_value in {"true", "1", "yes"},
					"description": row.get("description") or "",
				}
			)
		return classes


def write_classes(classes: list[dict[str, Any]]) -> None:
	"""Reemplaza el CSV de forma atómica y escribe siempre los encabezados."""
	CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
	temporary_path = CSV_PATH.with_suffix(CSV_PATH.suffix + ".tmp")
	try:
		with temporary_path.open("w", newline="", encoding="utf-8") as csv_file:
			writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES, extrasaction="ignore")
			writer.writeheader()
			for class_ in classes:
				row = {field: class_.get(field) for field in FIELDNAMES}
				if hasattr(row["date"], "isoformat"):
					row["date"] = row["date"].isoformat()
				writer.writerow(row)
		os.replace(temporary_path, CSV_PATH)
	finally:
		if temporary_path.exists():
			temporary_path.unlink()


def create_class(class_data: dict[str, Any]) -> dict[str, Any]:
	"""Crea una clase asignando el siguiente ID consecutivo."""
	classes = read_classes()
	new_class = dict(class_data)
	new_class["class_id"] = max((item["class_id"] for item in classes), default=0) + 1
	if hasattr(new_class.get("date"), "isoformat"):
		new_class["date"] = new_class["date"].isoformat()
	classes.append(new_class)
	write_classes(classes)
	return new_class


def update_class(class_id: int, updates: dict[str, Any]) -> dict[str, Any]:
	"""Actualiza los campos provistos de una clase, o falla si no existe."""
	classes = read_classes()
	for class_ in classes:
		if class_["class_id"] == class_id:
			class_.update(
				{key: value for key, value in updates.items() if value is not None and key != "class_id"}
			)
			if hasattr(class_.get("date"), "isoformat"):
				class_["date"] = class_["date"].isoformat()
			write_classes(classes)
			return class_
	raise ClassNotFoundError(f"No existe la clase con ID {class_id}")


def delete_class(class_id: int) -> dict[str, Any]:
	"""Elimina una clase existente y devuelve el registro eliminado."""
	classes = read_classes()
	for index, class_ in enumerate(classes):
		if class_["class_id"] == class_id:
			deleted = classes.pop(index)
			write_classes(classes)
			return deleted
	raise ClassNotFoundError(f"No existe la clase con ID {class_id}")


def get_classes_by_group(group: str) -> list[dict[str, Any]]:
	"""Devuelve las clases del grupo indicado (la lista puede estar vacía)."""
	return [class_ for class_ in read_classes() if class_["group"] == group]


def get_groups() -> list[str]:
	"""Devuelve los grupos no vacíos registrados, sin duplicados y ordenados."""
	return sorted({class_["group"].strip() for class_ in read_classes() if class_["group"].strip()})
