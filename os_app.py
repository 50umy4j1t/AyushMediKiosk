"""AgentOS entrypoint.

    uv run python os_app.py

Serves, on one origin:

    POST /agents/kiosk/runs        the intake agent (AgentOS)
    POST /workflows/speak/runs     the TTS workflow (AgentOS)
    /api/...                       everything else (api.py)
    /kiosk  /doctor                the two pages
    /docs                          OpenAPI

One origin is the point: Agno ships no CORS configuration, so serving the
pages from the same FastAPI app removes the entire problem rather than
working around it.

No reload=True. The reloader breaks connection lifecycles that AgentOS manages
in its FastAPI lifespan, and the failure looks like an unrelated bug.
"""

import config
from agno.os import AgentOS

import api
from kiosk import kiosk_agent
from workflows import speak

agent_os = AgentOS(
    id="medikiosk-os",
    description="MediKiosk -- AI clinical intake for hospital OPDs (SIH 2026 PS 26047)",
    agents=[kiosk_agent],
    workflows=[speak],
)

app = agent_os.get_app()
api.register(app)


if __name__ == "__main__":
    print(f"MediKiosk  |  {config.describe()}")
    print(f"  kiosk   http://localhost:{config.OS_PORT}/kiosk")
    print(f"  doctor  http://localhost:{config.OS_PORT}/doctor")
    print(f"  docs    http://localhost:{config.OS_PORT}/docs\n")
    agent_os.serve(app="os_app:app", port=config.OS_PORT)
