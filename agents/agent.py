import csv
import json
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI, OpenAIError


load_dotenv()


API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
LOG_FILE = Path(
    os.getenv(
        "AGENT_LOG_FILE",
        str(Path(__file__).with_name("conversation_log.csv")),
    )
)
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
CLASS_FIELDS = {
    "group",
    "hours",
    "date",
    "class_taught",
    "description",
}
_client: OpenAI | None = None


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_groups",
            "description": "Lista los nombres de los grupos que tienen clases registradas.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_classes",
            "description": (
                "Lista las clases registradas para un grupo. Utilícela para identificar "
                "una clase antes de modificarla o eliminarla."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group": {
                        "type": "string",
                        "description": "Nombre exacto del grupo.",
                    }
                },
                "required": ["group"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_class",
            "description": (
                "Prepara una nueva clase para crear. Requiere los campos obligatorios; "
                "el agente pedirá confirmación antes de guardarla."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group": {"type": "string", "description": "Nombre del grupo."},
                    "hours": {"type": "integer", "minimum": 0},
                    "date": {
                        "type": "string",
                        "format": "date",
                        "description": "Fecha de la clase en formato YYYY-MM-DD.",
                    },
                    "class_taught": {
                        "type": "boolean",
                        "description": (
                            "Indique false solo si el usuario dice explícitamente que "
                            "la clase no se dictó; en cualquier otro caso use true."
                        ),
                    },
                    "description": {
                        "type": "string",
                        "description": "Descripción o contenido de la clase.",
                    },
                },
                "required": sorted(CLASS_FIELDS - {"class_taught"}),
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_class",
            "description": (
                "Prepara cambios para una clase existente. Primero identifica la clase "
                "con list_classes. lookup_group identifica el grupo actual; se requiere "
                "class_id y al menos un campo a modificar. Solicite confirmación antes de guardar."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "class_id": {"type": "integer", "minimum": 1},
                    "lookup_group": {
                        "type": "string",
                        "description": "Grupo actual de la clase, usado para verificarla.",
                    },
                    "group": {"type": "string"},
                    "hours": {"type": "integer", "minimum": 0},
                    "date": {"type": "string", "format": "date"},
                    "class_taught": {"type": "boolean"},
                    "description": {"type": "string"},
                },
                "required": ["class_id", "lookup_group"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_class",
            "description": (
                "Prepara la eliminación de una clase existente. Primero identifica la "
                "clase con list_classes y solicite confirmación antes de eliminarla."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "class_id": {"type": "integer", "minimum": 1},
                    "lookup_group": {
                        "type": "string",
                        "description": "Grupo de la clase, usado para mostrar y verificar el registro.",
                    },
                },
                "required": ["class_id", "lookup_group"],
                "additionalProperties": False,
            },
        },
    },
]


def get_client() -> OpenAI:
    global _client

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Falta configurar la variable de entorno GROQ_API_KEY.")

    if _client is None:
        _client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
    return _client


def log_event(actor: str, message: str, tool_call: str = "") -> None:
    try:
        file_is_empty = not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

        with LOG_FILE.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["actor", "message", "tool_call", "timestamp"],
            )
            if file_is_empty:
                writer.writeheader()
            writer.writerow(
                {
                    "actor": actor,
                    "message": message,
                    "tool_call": tool_call,
                    "timestamp": datetime.now()
                    .astimezone()
                    .isoformat(timespec="seconds"),
                }
            )
    except OSError as error:
        print(f"Advertencia: no se pudo escribir el log del agente: {error}", file=sys.stderr)


def api_request(
    method: str,
    path: str,
    data: dict[str, Any] | None = None,
) -> Any:
    body = json.dumps(data, ensure_ascii=False).encode("utf-8") if data is not None else None
    request_details = {"method": method, "path": path, "data": data}
    log_event("api_request", json.dumps(request_details, ensure_ascii=False))

    try:
        request = Request(
            f"{API_BASE_URL}{path}",
            data=body,
            method=method,
            headers={"Content-Type": "application/json"},
        )
    except ValueError:
        result = {
            "error": True,
            "detail": "La configuración de la URL de la API no es válida.",
        }
        log_event("api_response", json.dumps(result, ensure_ascii=False))
        return result

    try:
        with urlopen(request, timeout=15) as response:
            try:
                response_text = response.read().decode("utf-8")
                result = json.loads(response_text)
                if not isinstance(result, (dict, list)):
                    raise ValueError
            except (UnicodeDecodeError, ValueError):
                result = {
                    "error": True,
                    "outcome_unknown": method != "GET",
                    "detail": (
                        "La API devolvió una respuesta inválida; "
                        "no se puede confirmar el resultado."
                    ),
                }
            log_event(
                "api_response",
                json.dumps({"status": response.status, "data": result}, ensure_ascii=False),
            )
            return result
    except HTTPError as error:
        response_text = error.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(response_text)
        except json.JSONDecodeError:
            detail = response_text
        result = {
            "error": True,
            "status": error.code,
            "outcome_unknown": method != "GET" and error.code >= 500,
            "detail": detail,
        }
        log_event("api_response", json.dumps(result, ensure_ascii=False))
        return result
    except (URLError, OSError) as error:
        result = {
            "error": True,
            "outcome_unknown": method != "GET",
            "detail": (
                "No se recibió una respuesta de la API. "
                "El resultado de la operación no se puede confirmar."
            ),
        }
        log_event(
            "api_response",
            json.dumps(
                {"error": str(error.reason), "result": result},
                ensure_ascii=False,
            ),
        )
        return result


def _validate_class_id(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return "class_id debe ser un entero positivo."
    return None


def _is_class_record(value: Any) -> bool:
    if (
        not isinstance(value, dict)
        or type(value.get("class_id")) is not int
        or value["class_id"] < 1
        or not CLASS_FIELDS.issubset(value)
        or not isinstance(value["group"], str)
        or type(value["hours"]) is not int
        or value["hours"] < 0
        or not isinstance(value["date"], str)
        or type(value["class_taught"]) is not bool
        or not isinstance(value["description"], str)
    ):
        return False

    try:
        date.fromisoformat(value["date"])
    except ValueError:
        return False
    return True


def _validate_class_fields(fields: dict[str, Any], *, complete: bool) -> str | None:
    if complete and set(fields) != CLASS_FIELDS:
        missing = sorted(CLASS_FIELDS - set(fields))
        return f"Faltan campos obligatorios para registrar la clase: {', '.join(missing)}."
    if not complete and not fields:
        return "Indique al menos un campo para modificar."

    unknown = set(fields) - CLASS_FIELDS
    if unknown:
        return f"Campos no admitidos: {', '.join(sorted(unknown))}."

    for field in ("group", "description"):
        if field in fields and (
            not isinstance(fields[field], str) or not fields[field].strip()
        ):
            return f"El campo {field} debe contener texto."

    if "hours" in fields and (
        isinstance(fields["hours"], bool)
        or not isinstance(fields["hours"], int)
        or fields["hours"] < 0
    ):
        return "hours debe ser un entero mayor o igual a cero."

    if "class_taught" in fields and not isinstance(fields["class_taught"], bool):
        return "class_taught debe ser verdadero o falso."

    if "date" in fields:
        if not isinstance(fields["date"], str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}",
            fields["date"],
        ):
            return "date debe tener formato YYYY-MM-DD."
        try:
            fields["date"] = date.fromisoformat(fields["date"]).isoformat()
        except ValueError:
            return "date debe tener formato YYYY-MM-DD y ser una fecha válida."

    return None


def _get_class_for_mutation(
    class_id: int,
    lookup_group: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not isinstance(lookup_group, str) or not lookup_group.strip():
        return None, {"error": True, "detail": "Indique el grupo actual de la clase."}

    query = urlencode({"group": lookup_group})
    result = api_request("GET", f"/classes?{query}")
    if isinstance(result, dict) and result.get("error"):
        return None, result
    if not isinstance(result, list) or any(
        not _is_class_record(class_record) for class_record in result
    ):
        return None, {
            "error": True,
            "detail": "La API devolvió un listado de clases con formato inesperado.",
        }

    for class_record in result:
        if isinstance(class_record, dict) and class_record.get("class_id") == class_id:
            return class_record, None
    return None, {
        "error": True,
        "detail": f"No se encontró la clase {class_id} en el grupo {lookup_group}.",
    }


def execute_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any] | list[Any]:
    if tool_name == "list_groups":
        result = api_request("GET", "/groups")
        if isinstance(result, dict) and result.get("error"):
            return result
        if not isinstance(result, list) or any(not isinstance(group, str) for group in result):
            return {"error": True, "detail": "La API devolvió una lista de grupos inválida."}
        return result

    if tool_name == "list_classes":
        group = arguments.get("group")
        if not isinstance(group, str) or not group.strip():
            return {"error": True, "detail": "Indique el grupo para listar sus clases."}
        query = urlencode({"group": group})
        result = api_request("GET", f"/classes?{query}")
        if isinstance(result, dict) and result.get("error"):
            return result
        if not isinstance(result, list) or any(
            not _is_class_record(class_record) for class_record in result
        ):
            return {"error": True, "detail": "La API devolvió una lista de clases inválida."}
        return result

    if tool_name == "create_class":
        payload = {field: arguments[field] for field in CLASS_FIELDS if field in arguments}
        payload.setdefault("class_taught", True)
        error = _validate_class_fields(payload, complete=True)
        if error:
            return {"error": True, "detail": error}
        return {
            "confirmation_required": True,
            "operation": {"tool": tool_name, "arguments": payload},
            "preview": payload,
        }

    if tool_name == "update_class":
        class_id = arguments.get("class_id")
        error = _validate_class_id(class_id)
        if error:
            return {"error": True, "detail": error}
        changes = {key: value for key, value in arguments.items() if key in CLASS_FIELDS}
        error = _validate_class_fields(changes, complete=False)
        if error:
            return {"error": True, "detail": error}

        current, lookup_error = _get_class_for_mutation(
            class_id,
            arguments.get("lookup_group"),
        )
        if lookup_error:
            return lookup_error
        assert current is not None
        after = {**current, **changes}
        return {
            "confirmation_required": True,
            "operation": {
                "tool": tool_name,
                "arguments": {"class_id": class_id, "changes": changes},
            },
            "preview": {"before": current, "after": after},
        }

    if tool_name == "delete_class":
        class_id = arguments.get("class_id")
        error = _validate_class_id(class_id)
        if error:
            return {"error": True, "detail": error}
        current, lookup_error = _get_class_for_mutation(
            class_id,
            arguments.get("lookup_group"),
        )
        if lookup_error:
            return lookup_error
        assert current is not None
        return {
            "confirmation_required": True,
            "operation": {
                "tool": tool_name,
                "arguments": {"class_id": class_id},
            },
            "preview": current,
        }

    return {"error": True, "detail": f"Tool desconocida: {tool_name}"}


def commit_pending_operation(operation: dict[str, Any]) -> dict[str, Any]:
    tool_name = operation["tool"]
    arguments = operation["arguments"]

    if tool_name == "create_class":
        result = api_request("POST", "/classes", arguments)
    elif tool_name == "update_class":
        class_id = arguments["class_id"]
        result = api_request(
            "PATCH",
            f"/classes/{class_id}",
            arguments["changes"],
        )
    elif tool_name == "delete_class":
        class_id = arguments["class_id"]
        result = api_request("DELETE", f"/classes/{class_id}")
    else:
        return {"error": True, "detail": f"Operación desconocida: {tool_name}"}

    if isinstance(result, dict) and result.get("error"):
        return {
            "status": "error",
            "action": tool_name,
            "data": result,
            "message": (
                "La API no confirmó el resultado. Verifique el registro antes de reintentar."
                if result.get("outcome_unknown")
                else "La API rechazó la operación."
            ),
        }

    if tool_name in {"create_class", "update_class"} and (
        not _is_class_record(result)
    ):
        return {
            "status": "error",
            "action": tool_name,
            "data": result,
            "message": (
                "La API respondió, pero no confirmó el resultado. "
                "Verifique el registro antes de reintentar."
            ),
        }

    if (
        tool_name == "delete_class"
        and (
            not isinstance(result, dict)
            or result.get("success") is not True
            or not _is_class_record(result.get("class"))
            or result["class"].get("class_id") != arguments["class_id"]
        )
    ):
        return {
            "status": "error",
            "action": tool_name,
            "data": result,
            "message": (
                "La API respondió, pero no confirmó el resultado. "
                "Verifique el registro antes de reintentar."
            ),
        }

    return {
        "status": "success",
        "action": tool_name,
        "data": result,
        "message": "Operación completada.",
    }


def call_llm(memory: list[dict[str, Any]]) -> Any:
    system_prompt = """
Usted es un asistente en español para el registro de clases de un docente.

La API permite listar grupos, listar clases por grupo, crear, modificar y eliminar clases.
Los campos de una clase son group, hours, date (YYYY-MM-DD), class_taught y description.
Para modificar o eliminar, identifique el registro usando list_classes y su class_id; si no
hay información suficiente sobre el grupo para encontrarlo, pregunte antes.

Reglas:
- Nunca invente datos ni complete campos obligatorios por suposición.
- Para crear, necesita cuatro campos obligatorios; class_taught es opcional. Si el usuario
  no indica claramente que la clase no se dictó, use true. Para modificar, necesita
  identificar la clase y al menos un valor nuevo. Si falta información, pregúntela sin
  llamar una tool de escritura.
- Antes de modificar o eliminar, consulte el grupo y el registro con list_classes.
- Las tools de escritura solo preparan una operación: el programa mostrará una vista previa
  y pedirá confirmación explícita antes de llamar a la API.
- No afirme que una operación se completó antes de recibir su resultado.
- Para consultas de grupos y clases, utilice las tools y responda con los datos obtenidos.
- No explique su razonamiento ni enumere los pasos realizados; presente únicamente el
  resultado necesario o la pregunta que deba responder el usuario.
- Su respuesta final SIEMPRE debe ser un único objeto JSON válido, sin Markdown, con las
  claves "status", "action", "message" y "data". status debe ser "message" o
  "needs_information". No incluya texto fuera del JSON.
"""
    client = get_client()
    request = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system_prompt}, *memory],
        "tools": TOOLS,
        "tool_choice": "auto",
    }
    try:
        return client.chat.completions.create(**request)
    except BadRequestError as error:
        if error.code != "tool_use_failed":
            raise
        return client.chat.completions.create(**request)


def _response_object(content: str | None) -> dict[str, Any]:
    if content:
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            result = None
        if isinstance(result, dict):
            result.setdefault("status", "message")
            result.setdefault("action", None)
            result.setdefault("message", "")
            result.setdefault("data", None)
            return result

    return {
        "status": "message",
        "action": None,
        "message": content or "No fue posible generar una respuesta.",
        "data": None,
    }


def _read_response(tool_name: str, data: dict[str, Any] | list[Any]) -> dict[str, Any]:
    if isinstance(data, dict) and data.get("error"):
        return {
            "status": "error",
            "action": tool_name,
            "message": "No se pudo consultar la información solicitada.",
            "data": data,
        }

    if tool_name == "list_groups":
        message = "Grupos disponibles:" if data else "No hay grupos registrados."
    else:
        message = "Clases registradas:" if data else "No hay clases registradas para ese grupo."

    return {
        "status": "message",
        "action": tool_name,
        "message": message,
        "data": data if data else None,
    }


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, bool):
            text = "Sí" if value else "No"
        elif value is None:
            text = "—"
        else:
            text = str(value)
        return text.replace("|", "\\|").replace("\n", " ")

    header_row = "| " + " | ".join(headers) + " |"
    separator_row = "| " + " | ".join("---" for _ in headers) + " |"
    data_rows = [
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join([header_row, separator_row, *data_rows])


def _class_table(records: list[dict[str, Any]]) -> str:
    fields = [
        ("class_id", "ID"),
        ("group", "Grupo"),
        ("hours", "Horas"),
        ("date", "Fecha"),
        ("class_taught", "Dictada"),
        ("description", "Descripción"),
    ]
    fields = [
        (field, label)
        for field, label in fields
        if any(field in record for record in records)
    ]
    return _table(
        [label for _, label in fields],
        [[record.get(field) for field, _ in fields] for record in records],
    )


def _format_data(data: Any) -> str:
    if data is None:
        return ""
    if isinstance(data, list) and all(isinstance(item, str) for item in data):
        return _table(["Grupo"], [[group] for group in data])
    if isinstance(data, list) and all(isinstance(item, dict) for item in data):
        if all("class_id" in item for item in data):
            return _class_table(data)
        return _table(
            ["Elemento"],
            [[", ".join(f"{key}: {value}" for key, value in item.items())] for item in data],
        )
    if isinstance(data, dict):
        if isinstance(data.get("class"), dict):
            return _format_data(data["class"])
        if "class_id" in data:
            return _class_table([data])
        detail = data.get("detail")
        if isinstance(detail, dict):
            return _format_data(detail)
        if detail is not None:
            return str(detail)
        return _table(
            ["Dato", "Valor"],
            [[key, value] for key, value in data.items()],
        )
    return str(data)


def _format_response(result: dict[str, Any]) -> str:
    message = str(result.get("message") or "").strip()
    status = result.get("status")

    if status == "needs_confirmation":
        action_labels = {
            "create_class": "Registrar una clase",
            "update_class": "Modificar una clase",
            "delete_class": "Eliminar una clase",
        }
        action = action_labels.get(result.get("action"), "Confirmar operación")
        lines = [f"**{action}**"]
        preview = result.get("preview")
        if isinstance(preview, dict) and "before" in preview and "after" in preview:
            lines.extend(
                [
                    "",
                    "**Registro actual**",
                    _class_table([preview["before"]]),
                    "",
                    "**Quedaría así**",
                    _class_table([preview["after"]]),
                ]
            )
        elif isinstance(preview, dict) and "class_id" in preview:
            lines.extend(["", _class_table([preview])])
        elif isinstance(preview, dict):
            lines.extend(["", _class_table([preview])])
        if message:
            lines.extend(["", message])
        return "\n".join(lines)

    lines = [message] if message else []
    data = result.get("data")
    formatted_data = _format_data(data)
    if formatted_data:
        lines.extend(["", formatted_data] if lines else [formatted_data])
    return "\n".join(lines) or "No hay información para mostrar."


def _confirmation_result(
    status: str,
    operation: dict[str, Any],
    preview: Any,
    message: str,
) -> dict[str, Any]:
    return {
        "status": status,
        "action": operation["tool"],
        "message": message,
        "data": None,
        "preview": preview,
    }


def _confirmation_choice(user_input: str) -> str | None:
    normalized = re.sub(r"[^\wáéíóúñ]+", " ", user_input.casefold()).strip()
    if normalized in {
        "si",
        "sí",
        "confirmo",
        "confirmar",
        "acepto",
        "dale",
        "adelante",
        "ok",
        "okay",
        "si confirmo",
        "sí confirmo",
        "si por favor",
        "sí por favor",
    }:
        return "yes"
    if normalized in {"no", "cancelar", "cancelo", "no gracias"}:
        return "no"
    return None


def _append_assistant_result(
    memory: list[dict[str, Any]],
    result: dict[str, Any],
) -> str:
    output = _format_response(result)
    memory.append({"role": "assistant", "content": output})
    log_event("agent", output)
    return output


def _run_llm_turn(
    memory: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    last_read: tuple[str, dict[str, Any] | list[Any]] | None = None

    while True:
        try:
            response = call_llm(memory)
        except (OpenAIError, RuntimeError) as error:
            log_event(
                "llm_error",
                json.dumps(
                    {
                        "model": MODEL,
                        "exception": type(error).__name__,
                        "status_code": getattr(error, "status_code", None),
                        "code": getattr(error, "code", None),
                    },
                    ensure_ascii=False,
                ),
            )
            return (
                {
                    "status": "error",
                    "action": None,
                    "message": (
                        "No se pudo procesar la solicitud con el servicio de lenguaje. "
                        "Inténtelo nuevamente; el error técnico quedó registrado."
                    ),
                    "data": None,
                },
                None,
            )
        assistant_message = response.choices[0].message
        dumped_message = assistant_message.model_dump(exclude_none=True)
        memory.append(dumped_message)
        log_event(
            "agent",
            json.dumps(dumped_message, ensure_ascii=False),
        )

        if not assistant_message.tool_calls:
            if last_read is not None:
                tool_name, tool_result = last_read
                return _read_response(tool_name, tool_result), None
            return _response_object(assistant_message.content), None

        pending: dict[str, Any] | None = None
        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError as error:
                result: dict[str, Any] | list[Any] = {
                    "error": True,
                    "detail": f"Argumentos JSON inválidos: {error.msg}.",
                }
                arguments = {}
            else:
                if not isinstance(arguments, dict):
                    result = {
                        "error": True,
                        "detail": "Los argumentos de la tool deben ser un objeto JSON.",
                    }
                elif pending is not None:
                    result = {
                        "error": True,
                        "detail": (
                            "Procesá una sola operación de escritura por vez; "
                            "la operación anterior requiere confirmación."
                        ),
                    }
                else:
                    log_event(
                        "agent",
                        json.dumps(arguments, ensure_ascii=False),
                        tool_call=tool_name,
                    )
                    result = execute_tool(tool_name, arguments)
                    if tool_name in {"list_groups", "list_classes"}:
                        last_read = (tool_name, result)
                    if (
                        isinstance(result, dict)
                        and result.get("confirmation_required")
                    ):
                        pending = result

            result_text = json.dumps(result, ensure_ascii=False)
            log_event("tool", result_text, tool_call=tool_name)
            memory.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result_text,
                }
            )
            if isinstance(result, dict) and result.get("error"):
                if tool_name in {"list_groups", "list_classes"}:
                    return _read_response(tool_name, result), None
                return (
                    {
                        "status": "error",
                        "action": tool_name,
                        "message": "La herramienta no pudo completar la operación.",
                        "data": result,
                    },
                    None,
                )

        if pending is not None:
            operation = pending["operation"]
            return (
                _confirmation_result(
                    "needs_confirmation",
                    operation,
                    pending["preview"],
                    "Revise la información. ¿Confirma esta operación? Responda sí o no.",
                ),
                pending,
            )


def run_agent() -> None:
    memory: list[dict[str, Any]] = []
    pending_operation: dict[str, Any] | None = None

    print("Agente de registro de clases iniciado.")
    print("Escriba 'salir' para terminar.\n")

    while True:
        user_input = input("Usted: ").strip()
        if not user_input:
            continue
        if user_input.casefold() in {"salir", "exit", "quit"}:
            print("Agente finalizado.")
            break

        memory.append({"role": "user", "content": user_input})
        log_event("user", user_input)

        if pending_operation is None:
            result, pending_operation = _run_llm_turn(memory)
        else:
            choice = _confirmation_choice(user_input)
            if choice == "yes":
                result = commit_pending_operation(pending_operation["operation"])
                pending_operation = None
            elif choice == "no":
                result = _confirmation_result(
                    "cancelled",
                    pending_operation["operation"],
                    pending_operation["preview"],
                    "Operación cancelada; no se modificó el registro.",
                )
                pending_operation = None
            else:
                result = _confirmation_result(
                    "needs_confirmation",
                    pending_operation["operation"],
                    pending_operation["preview"],
                    "Responda sí para confirmar o no para cancelar la operación.",
                )

        output = _append_assistant_result(memory, result)
        print(f"\nAgente: {output}\n")


if __name__ == "__main__":
    run_agent()
