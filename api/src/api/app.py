from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from .types import ClassCreate, ClassResponse, ClassUpdate
from sql_tools import (
    ClassNotFoundError,
    close_database,
    create_class as save_class,
    delete_class,
    get_classes_by_group,
    get_groups,
    initialize_database,
    update_class as save_class_update,
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    try:
        initialize_database()
        yield
    finally:
        close_database()


app = FastAPI(lifespan=lifespan)

@app.get("/")
def root():
    return {"message": "Bienvenido a la API de registro diario docente."}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/classes", response_model=list[ClassResponse])
def get_classes(group: str = Query(..., description="Nombre del grupo")):
    return get_classes_by_group(group)


@app.get("/groups", response_model=list[str])
def list_groups():
    return get_groups()


@app.post("/classes", status_code=201, response_model=ClassResponse)
def create_class(class_: ClassCreate):
    return save_class(class_.model_dump())


@app.patch("/classes/{class_id}", response_model=ClassResponse)
def update_class(class_id: int, class_update: ClassUpdate):
    try:
        return save_class_update(class_id, class_update.model_dump(exclude_unset=True))
    except ClassNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

@app.delete("/classes/{class_id}")
def delete_class_endpoint(class_id: int):
    try:
        deleted_class = delete_class(class_id)
        return {"success": True, "class": deleted_class}
    except ClassNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
