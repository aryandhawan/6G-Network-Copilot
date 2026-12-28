# 6G Network Copilot

**Ask about wireless coverage in plain English. Get a ray-traced heatmap and real metrics back.**

6G Network Copilot is an AI agent that runs physics-based radio simulations for you. Describe a transmitter layout in a chat, and the agent runs a [Sionna RT](https://nvlabs.github.io/sionna/) ray-tracing simulation, computes coverage metrics, renders a heatmap with the transmitters marked, and answers follow-up questions from the results. Conversations are stored in Postgres, so the agent remembers earlier runs within a session.

Built by [Tandem AI Labs](https://tandem-ai.tech).

![Coverage heatmap](docs/heatmap.png)

**Live demo:** https://network.tandem-ai.tech/ *(running for a limited time only till 31st decemeber)*

---

## What it does

- **Natural-language coverage analysis.** "Run a radio map on the street canyon with two transmitters at 44 dBm and tell me the dead-zone percentage."
- **Ray-traced radio maps.** Best-server signal strength over a grid, computed with Sionna RT on built-in scenes (street canyon, Munich).
- **Real metrics, not guesses.** Dead-zone share, no-signal share, signal percentiles and the strongest-server split per transmitter, all computed from the simulation output.
- **Link analysis.** Line-of-sight, path gain and RMS delay spread between a transmitter and a receiver.
- **A heatmap that is easy to trust.** Fixed -120 to -20 dBm color scale so images are comparable, transmitters marked and labelled, and cells with no signal shown in gray.
- **Conversation memory.** Follow-ups like "which transmitter covers more of the area?" are answered from stored results without re-running the simulation.
- **Run history.** Every simulation is logged to Postgres with its inputs, metrics and artifact ID.

## Example prompts

```text
List the available scenes.

Run a radio map on simple_street_canyon with two transmitters: tx1 at [0, 30, 10]
with power 44 dBm and tx2 at [40, -30, 10] with power 44 dBm. Use a -95 dBm
threshold and a 5 meter cell size. Tell me the dead-zone percentage and the
median signal level.

Which transmitter covers more of the area, and what share does each one have?

Run a paths analysis with tx1 at [0, 30, 10] and a receiver at [5, 30, 1.5].
Is the link line-of-sight, and what is the path gain?
```

## Architecture

```mermaid
flowchart LR
    U[Browser] -->|HTTPS| C[Caddy]
    C --> S[Streamlit UI]
    S -->|POST /chat, GET /artifacts/id| A[FastAPI]
    A --> G[LangChain agent<br/>Groq LLM]
    G -->|tool calls| T[Sionna RT engine<br/>metrics + heatmap]
    G <-->|checkpointer| P[(Postgres)]
    A -->|run history| P
    T --> F[(Artifacts volume<br/>PNG heatmaps)]
    A -->|serves| F
```

**Request flow**

1. The Streamlit UI sends the user's message and a session ID to `POST /chat`.
2. The FastAPI backend runs the LangChain agent with the session ID as the LangGraph `thread_id`. Past messages are loaded automatically from Postgres.
3. The model calls tools (`list_scenes`, `run_radio_map`, `run_paths`). Each tool runs a Sionna RT simulation and returns a JSON result with metrics.
4. For radio maps, the engine also renders a heatmap, saves it under a random 32-character ID and returns only that ID.
5. The backend scans only the current turn's tool messages, collects artifact IDs and returns `{response, artifacts}`. The model never has to write image URLs.
6. The UI fetches each image from `GET /artifacts/{id}` and displays it in the chat.

## Metrics

All metrics are computed in a separate, pure-NumPy module that is tested against hand-computed values on synthetic data.

**Radio map**

| Metric | Meaning |
| --- | --- |
| `dead_zone_pct` | Share of all cells whose best signal is below the threshold, including cells with no signal |
| `no_signal_pct` | Share of cells with zero received power (unreachable in the simulation) |
| `signal_dbm` p10 / p50 / p90 | Percentiles of the best signal over cells that receive any signal |
| `strongest_server_share_pct` | For each transmitter, the share of covered cells where it is the strongest |

**Paths (per transmitter-receiver link)**

| Metric | Meaning |
| --- | --- |
| `strongest_path_gain_db`, `total_path_gain_db` | Gain of the best path and of all paths combined |
| `rms_delay_spread_ns` | RMS delay spread of the multipath channel |
| `los` | Whether a path with no interactions (a direct path) exists |

The agent is instructed to report only what the tools return. It does not return SINR, throughput or other quantities the simulation does not compute, and it cannot see the heatmap image, so it describes coverage from the numbers only.

## Tech stack

| Layer | Technology |
| --- | --- |
| Simulation | NVIDIA Sionna RT 2.2.1 (Mitsuba 3 / Dr.Jit) |
| Agent | LangChain `create_agent`, Groq `openai/gpt-oss-120b` |
| Agent memory | LangGraph `AsyncPostgresSaver` checkpointer |
| Backend | FastAPI, Pydantic, SQLAlchemy (async), psycopg 3 |
| Database | PostgreSQL 16 |
| UI | Streamlit |
| Plotting | Matplotlib |
| Packaging | Docker, Docker Compose |
| Deployment | Azure VM (Ubuntu 24.04), Caddy with automatic HTTPS |

## API

| Endpoint | Description |
| --- | --- |
| `GET /health` | Liveness check |
| `POST /chat` | Send a message; returns the reply text and any generated artifacts |
| `GET /artifacts/{id}` | Serves a heatmap PNG. IDs are validated against `[0-9a-f]{32}` before touching disk |

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-1", "message": "List the available scenes."}'
```

Response:

```json
{
  "response": "...",
  "artifacts": [{ "id": "d596ba34...", "url": "/artifacts/d596ba34..." }]
}
```

## Project structure

```text
.
├── app/
│   ├── main.py            # FastAPI app: lifespan, /health, /chat, /artifacts
│   ├── agent.py           # LangChain agent, tools and system prompt
│   ├── sionna_engine.py   # Sionna RT scenes, radio maps and path simulation
│   ├── metrics.py         # Coverage and link metrics (pure NumPy)
│   ├── db.py              # Async SQLAlchemy engine and session
│   ├── models.py          # Run table (simulation history)
│   └── base.py            # Declarative base
├── streamlit/
│   └── app.py             # Chat UI
├── Dockerfile
├── docker-compose.yml
├── Caddyfile
└── requirements.txt
```

## Run it locally with Docker

**Prerequisites:** Docker with Compose, and a [Groq](https://console.groq.com) API key.

1. Clone the repository.
2. Create a `.env.prod` file next to `docker-compose.yml`. Never commit it.

   ```bash
   GROQ_API_KEY=your_key
   POSTGRES_USER=postgres
   POSTGRES_PASSWORD=choose_a_password_with_letters_and_digits
   POSTGRES_DB=copilot_6g
   DB_URI=postgresql://postgres:<password>@database:5432/copilot_6g
   DATABASE_URL=postgresql+psycopg://postgres:<password>@database:5432/copilot_6g
   ARTIFACTS_DIR=/data/artifacts
   ```

   The two URIs use the same password. The host is `database`, the Compose service name. The first URI is for the LangGraph checkpointer, the second for SQLAlchemy.

3. Build and start:

   ```bash
   docker compose build
   docker compose up -d
   ```

4. Open the UI at http://localhost:8501 if you publish that port in `docker-compose.yml`, or behind Caddy if you use a domain.

Useful commands: `docker compose ps`, `docker compose logs -f backend`, `docker compose down` (keeps data), `docker compose down -v` (deletes the database and artifacts).

## Deployment

The live demo runs on a single Azure VM (4 vCPU, 16 GB RAM, Ubuntu 24.04) with Docker Compose:

- Postgres and the artifacts folder live on named Docker volumes, so data survives redeploys.
- The database and the API are not published to the host. Only Caddy exposes ports 80 and 443, and Caddy gets and renews the HTTPS certificate automatically.
- Secrets live in `.env.prod` on the VM with `chmod 600` and are excluded from git and from the image.
- All services use `restart: unless-stopped`, so they come back after a reboot.

## Design decisions

- **Tools return small results.** The model gets metrics and an artifact ID, never image bytes or file paths. The server, not the model, turns IDs into URLs.
- **Only this turn's artifacts are returned.** The server scans messages after the last user message, so an old heatmap is never attached to a later reply.
- **Rendering never blocks metrics.** If heatmap rendering fails, the tool still returns the metrics with an error flag.
- **Safe file serving.** Artifact IDs are random UUIDs and are validated with a strict pattern before any file access.
- **One source of truth for memory.** Conversation history lives in the LangGraph checkpointer tables, and the app's own table stores only simulation runs.

## Limitations

- Radio maps are produced by a sampling-based ray tracer, so very large scenes such as Munich show sparse coverage far from the transmitter, and results depend on the solver's sample count.
- The simulation call is synchronous inside the API process, so a long run on a large scene can delay other requests. A worker thread or job queue is the next step.
- There is no authentication or rate limiting. It is built as a short-lived demo.
- Runs on CPU. A GPU would speed up large scenes.

## Roadmap

- Restore past messages after a page reload (read the thread back from the checkpointer)
- Run simulations in a background worker
- Authentication with signed image URLs
- Building outlines and threshold contours on the heatmap
- More scenes and user-supplied transmitter layouts

## About

Built by Aryan at **[Tandem AI Labs](https://tandem-ai.tech)**, an AI agency that builds custom RAG, agentic and automation systems. Want something like this for your business? [Book a free 15-minute audit](https://YOUR-CAL-COM-LINK).

## Acknowledgements

[NVIDIA Sionna RT](https://nvlabs.github.io/sionna/) for differentiable ray tracing, [LangChain](https://www.langchain.com/) and [LangGraph](https://www.langchain.com/langgraph) for the agent framework, and [Groq](https://groq.com) for fast inference.