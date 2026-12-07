import csv
import os, datetime

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel


app = FastAPI()


CLASSES_FILE = "clases.csv"

class ClassCreate(BaseModel):
    subject: str
    group: str
    hours: int
    date: datetime.date
    class_taught: bool


def ensure_classes_file():
    if not os.path.exists(CLASSES_FILE):
        with open(CLASSES_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["subject", "group", "hours", "date", "class_taught"]
            )
            writer.writeheader()


def read_classes():
    ensure_classes_file()

    classes = []

    with open(CLASSES_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            classes.append({
                "subject": row["subject"],
                "group": row["group"],
                "hours": int(row["hours"]),
                "date": datetime.datetime.strptime(row["date"], "%Y-%m-%d").date(),
                "class_taught": row["class_taught"] == "True"
            })

    return classes


def write_classes(classes):
    with open(CLASSES_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["subject", "group", "hours", "date", "class_taught"]
        )

        writer.writeheader()

        for class_ in classes:
            writer.writerow(class_)


@app.get("/inventory")
def get_inventory():
    return read_classes()


@app.post("/inventory", status_code=201)
def create_class(class_: ClassCreate):
    classes = read_classes()

    if class_.hours < 0:
        raise HTTPException(
            status_code=400,
            detail="La cantidad de horas no puede ser negativa"
        )

    new_id = 1

    if classes:
        new_id = max(class_["id"] for class_ in classes) + 1

    new_class = {
        "id": new_id,
        "subject": class_.subject,
        "group": class_.group,
        "hours": class_.hours,
        "date": class_.date,
        "class_taught": class_.class_taught
    }

    classes.append(new_class)
    write_classes(classes)

    return new_class


@app.patch("/inventory/{class_id}")
def update_class(class_id: int, class_update: ClassUpdate):
    classes = read_classes()

    for class_ in classes:
        if class_["id"] == class_id:
            new_quantity = class_["hours"] + class_update.hours

            if new_quantity < 0:
                raise HTTPException(
                    status_code=400,
                    detail="La operación dejaría el stock en negativo"
                )

            class_["hours"] = new_quantity
            write_classes(classes)

            return class_

    raise HTTPException(
        status_code=404,
        detail="Clase no encontrada"
    )
