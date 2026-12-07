# registro-diario-docente
Proyecto de desarrollo de app de registro de actividad diaria para docentes (desarrollo de cursos).

## Agente de registro de clases

El agente conversacional de `agents/tools/agent.py` usa Groq para interpretar mensajes y la API
local para consultar grupos y clases, crear registros, modificarlos o eliminarlos. Las operaciones
de escritura muestran una vista previa y requieren una respuesta explícita de confirmación antes
de llamar a la API. Las respuestas del agente se imprimen como objetos JSON.

Configura `GROQ_API_KEY` y, opcionalmente, `GROQ_MODEL`, `API_BASE_URL` (por defecto
`http://127.0.0.1:8000`) y `AGENT_LOG_FILE`. Desde una terminal, inicia la API en `api/`:

```sh
uv run uvicorn src.api.app:app --reload
```

En otra terminal, desde la raíz del repositorio, inicia el agente:

```sh
uv run --project api python agents/tools/agent.py
```

El agente conserva el contexto durante la sesión. Registra cada mensaje, llamada a tool y
solicitud/respuesta de la API en modo append en `agents/tools/conversation_log.csv`; la ruta se
puede cambiar con `AGENT_LOG_FILE`. Escribe `salir` para finalizar.
