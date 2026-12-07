# registro-diario-docente
Proyecto de desarrollo de app de registro de actividad diaria para docentes (desarrollo de cursos).

## Agente de registro de clases

El agente conversacional de `agents/agent.py` usa Groq para interpretar mensajes y la API
local para consultar grupos y clases, crear registros, modificarlos o eliminarlos. Las operaciones
de escritura muestran una vista previa y requieren una respuesta explícita de confirmación antes
de llamar a la API. Las respuestas del agente se imprimen como objetos JSON. El agente no se
conecta directamente a Supabase: solo la API necesita `DATABASE_URL`; el agente usa `API_BASE_URL`.

Configura `DATABASE_URL` con la URL PostgreSQL del pooler de Supabase y `GROQ_API_KEY`;
opcionalmente, configura `GROQ_MODEL`, `API_BASE_URL` (por defecto
`http://127.0.0.1:8000`) y `AGENT_LOG_FILE`. En desarrollo, la API carga `DATABASE_URL`
desde el `.env` de la raíz del repositorio. Usa la URL del pooler con SSL y no subas el
archivo `.env` al repositorio. Desde una terminal, inicia la API en `api/`:

```sh
uv run uvicorn src.api.app:app --reload
```

En otra terminal, desde la raíz del repositorio, inicia el agente:

```sh
uv run --project api python agents/agent.py
```

El agente conserva el contexto durante la sesión. Registra cada mensaje, llamada a tool y
solicitud/respuesta de la API en modo append en `agents/conversation_log.csv`; la ruta se
puede cambiar con `AGENT_LOG_FILE`. Escribe `salir` para finalizar.

Al iniciar, la API crea la tabla `classes` si todavía no existe; no importa los datos del antiguo
`clases.csv` ni borra tablas existentes. La URL debe ser una cadena de conexión PostgreSQL de
Supabase, no una clave de la API REST.
