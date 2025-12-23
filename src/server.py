import argparse

import uvicorn
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from starlette.responses import JSONResponse

from executor import Executor


def build_agent_card(base_url: str) -> AgentCard:
    skill = AgentSkill(
        id="ecoagent.naive_last_value",
        name="EcoAgent naive last value forecaster",
        description=(
            "Baseline forecasting agent for EcoAgent's ConstraintBench housing task, "
            "which predicts using the last observed target value."
        ),
        examples=[
            """
            {
              "note": "This agent ignores the input text and instead talks to the "
                      "EcoAgent green environment via GREEN_AGENT_URL to run a full "
                      "evaluation using a naive last value policy."
            }
            """
        ],
        tags=["forecasting", "baseline", "ecoagent"],
    )

    return AgentCard(
        name="EcoAgent White Agent (Naive Last Value)",
        description=(
            "A white forecasting agent that uses a naive last value strategy and "
            "evaluates against the EcoAgent ConstraintBench housing environment."
        ),
        url=base_url,
        version="1.0.0",
        protocolVersion="0.3.0",
        preferredTransport="JSONRPC",
        defaultInputModes=["text"],
        defaultOutputModes=["text"],
        capabilities=AgentCapabilities(streaming=True),
        skills=[skill],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9009)
    parser.add_argument(
        "--public-url",
        default=None,
        help="Public URL for this agent (used in the agent card).",
    )
    args = parser.parse_args()

    bind_host = args.host
    port = args.port

    base_url = args.public_url or f"http://{bind_host}:{port}/"

    agent_card = build_agent_card(base_url=base_url)

    request_handler = DefaultRequestHandler(
        agent_executor=Executor(),
        task_store=InMemoryTaskStore(),
    )

    server = A2AStarletteApplication(
        agent_card=agent_card,
        http_handler=request_handler,
    )

    app = server.build()

    async def healthz(request):
        return JSONResponse({"ok": True})

    app.add_route("/healthz", healthz)

    uvicorn.run(app, host=bind_host, port=port)


if __name__ == "__main__":
    main()