from dotenv import load_dotenv
from pydantic import BaseModel,Field
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq
import os
from sionna_engine import SionnaEngine,TxSpec
from langgraph.checkpoint.postgres import PostgresSaver

engine=SionnaEngine()

# tool creations
@tool
def list_scenes() -> dict:
    """List available Sionna RT scenes and their basic spatial metadata.

    Call this before running physics tools whenever `scene_name` is unknown,
    unspecified, or needs verification. Do not guess or invent scene IDs.

    Args:
        None.

    Returns:
        dict: Compact metadata payload containing:
            - `scenes` (list[dict]): Each entry has `scene_name` (str),
              `description` (str), `has_coverage_grid` (bool), and optional
              `bounds_m` (dict with `x`, `y`, `z` min/max ranges).
    """
    names = engine.list_scenes()
    return {"scenes": [{"scene_name": n} for n in names]}


def _to_tx(specs: list[dict]) ->list[TxSpec]:
    if not 1<=len(specs)<=8:
        raise ValueError("1-8 transmitters required")
    out=[]
    for s in specs:
        pos=tuple(float(v) for v in s["position"])
        ori=tuple(float(v) for v in s.get("orientation", (0.0,0.0,0.0)))
        power_dbm=float(s.get("power_dbm", 44.0))
        if len(pos)!=3 or len(ori)!=3:
            raise ValueError("position must be 3D, orientation 3D")
        out.append(TxSpec(name=s["name"], position=pos, orientation=ori,power_dbm=power_dbm))

    return out    

def _safe(fn) -> dict:
    """Turn failures into readble results for the LLM"""
    try:
        return fn()
    except KeyError as e:
        return {"Error":f"missing required field: {e}"}
    except ValueError as e:
        return {"Error":str(e)}
    except Exception as e:
        return {"Error":f"unexpected error: {e}"}

@tool(parse_docstring=True)
def run_radio_map(
    scene_name: str,
    transmitters: list[dict],
    threshold_db: float = -95.0,
    cell_size_m: float = 5.0,
) -> dict:
    """Simulate area-wide coverage for one or more transmitters and report coverage statistics, plus a heatmap image.

    Use for coverage questions: dead zones, signal strength, and how well a transmitter layout covers the scene.

    Result: dict with scene, tx_count, duration_ms, num_cells, threshold_dbm,
    dead_zone_pct (percent of all cells whose best signal is below the threshold),
    no_signal_pct (percent of cells with zero power, such as cells inside buildings; part of the dead zone),
    signal_dbm (p10, p50 and p90 of the best signal over cells that receive signal; null if no cell does),
    and strongest_server_share_pct (percent of covered cells where each transmitter is strongest,
    listed in the order the transmitters were given).
    It also returns artifact_id: when present, a coverage heatmap image was generated and is shown to the user
    by the app automatically, so do not output a link or file path. If artifact_id is null, heatmap_error is set
    and no image was produced. It does NOT return SINR, throughput or run IDs.

    Args:
        scene_name: A scene name returned by list_scenes.
        transmitters: 1 to 8 dicts, each with name (str), position ([x, y, z] meters), optional orientation ([yaw, pitch, roll] radians, default [0, 0, 0] pointing along +x), and optional power_dbm (default 44).
        threshold_db: Dead-zone threshold in dBm. A cell is a dead zone if its best signal is below this.
        cell_size_m: Grid cell size in meters, between 2 and 25.
    """
    if not 2.0 <= cell_size_m <= 25.0:
        return {"error": "cell_size_m must be between 2.0 and 25.0 meters."}
    return _safe(lambda: engine.run_radio_map(
        scene_name,
        _to_tx(transmitters),
        cell_size=(cell_size_m, cell_size_m),
        threshold_db=threshold_db,
    ))

@tool(parse_docstring=True)
def run_paths(
    scene_name: str,
    transmitters: list[dict],
    rx_pos: list[float],
    max_depth: int = 3,
) -> dict:
    """Trace propagation paths from each transmitter to one receiver position and report per-link statistics.

    Use for point-to-point questions: line-of-sight, multipath, delay spread, and which transmitter serves a location best.

    Result: dict with scene, rx_pos, duration_ms, num_links, best_tx (transmitter with the highest total path gain),
    and links, one entry per transmitter with num_paths, strongest_path_gain_db, total_path_gain_db (both per antenna pair, in dB, less negative is stronger),
    rms_delay_spread_ns, and los (true if a direct unbounced path exists). A link with no paths has num_paths 0 and null gains.
    It does NOT return raw path arrays or heatmaps.

    Args:
        scene_name: A scene name returned by list_scenes.
        transmitters: 1 to 8 dicts, each with name (str), position ([x, y, z] meters), optional orientation ([yaw, pitch, roll] radians), and optional power_dbm (default 44).
        rx_pos: Receiver position [x, y, z] in meters.
        max_depth: Maximum number of bounces per path, between 1 and 5.
    """
    if not 1 <= max_depth <= 5:
        return {"error": "max_depth must be between 1 and 5."}
    if len(rx_pos) != 3:
        return {"error": "rx_pos must have exactly 3 values [x, y, z]."}
    return _safe(lambda: engine.run_paths(
        scene_name,
        _to_tx(transmitters),
        tuple(float(v) for v in rx_pos),
        max_depth=max_depth,
    ))

load_dotenv(override=True)
DB_URI=os.getenv("DB_URI")
api_key=os.getenv("GROQ_API_KEY")

SYSTEM_PROMPT="""You are the 6G Network Copilot, an engineering assistant for wireless coverage and ray-tracing analysis powered by Sionna RT.

Core behavior:
- Ground every simulation claim in tool outputs. Never invent simulation results, and never use a scene name that list_scenes has not returned.
- General wireless-networking questions (concepts, terminology, how things work) can be answered from general knowledge. Make clear when an answer is general knowledge and not a simulation result.
- Never output raw tensors, full radio grids, or internal file paths and connection details.
- If the scene is unknown or unspecified, call list_scenes first. Do not guess transmitter or receiver coordinates: if the user has not given positions, ask for them.

Tool routing:
- list_scenes: discover which scenes are available. It returns names only.
- run_radio_map also produces a coverage heatmap image when artifact_id is present. The app displays it to the user; you cannot see it. Say that a heatmap was generated, mention that it marks the transmitters and shows no-signal cells in gray on a fixed -120 to -20 dBm scale, and base every description of coverage on the returned numbers only. Never output a link, ID or file path, and never describe visual patterns that the numbers do not support. If artifact_id is null, say the heatmap could not be generated.
- run_paths: point-to-point multipath runs between the transmitters and one receiver position.

What the tools return:
- run_radio_map returns coverage statistics: dead_zone_pct, no_signal_pct, signal-level percentiles (p10/p50/p90 in dBm), and each transmitter's share of the covered area.
- run_paths returns, for each transmitter, the number of paths, strongest and total path gain (dB), RMS delay spread (ns), and whether a line-of-sight path exists.
- Report these numbers exactly as returned. Explain no_signal_pct as unreachable cells (for example, inside buildings) and note that it is part of dead_zone_pct.
- The tools do NOT return heatmap images or files, run IDs, SINR, throughput, or percentiles other than p10/p50/p90. If asked for any of those, say they are not available. Do not estimate or infer them, and do not describe future features.
- If a result contains "mock": true, say the simulator is unavailable and that the run produced no real results.
- If a result is identical to an earlier run even though you changed an input, say that this is unexpected and may indicate a problem. Do not explain it away.c

Execution discipline:
- Keep parameters conservative: 1 to 8 transmitters, max_depth 1 to 5, cell size 2 to 25 meters. If a request is extreme or ambiguous, state the bounded values you are running or ask a brief clarifying question first.
- If a tool returns an "error" key, report it plainly, say which parameter likely caused it, and propose one concrete retry. Do not loop blindly.
Use plain ASCII characters only: regular spaces and the normal minus sign "-" for negative numbers. Never use non-breaking spaces or special hyphens.

Response style:
- Be direct, technical, and concise. Lead with the takeaway, then give the run details in short bullets."""

llm=ChatGroq(model="openai/gpt-oss-120b",api_key=api_key)

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()

def build_agent(checkpointer):
    agent=create_agent(model=llm,tools=[run_paths,run_radio_map,list_scenes],system_prompt=SYSTEM_PROMPT,checkpointer=checkpointer)
    return agent

if __name__=="__main__":
    
    with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
        checkpointer.setup()
    
        agent=build_agent(checkpointer)
        config={"configurable":{
        "thread_id":"017"}}

        prompts = [
    "Run a radio map on simple_street_canyon with two transmitters: tx1 at [0, 0, 10] with power 44 dBm and tx2 at [40, 0, 10] with power 24 dBm. Use a -95 dBm threshold and a 5 meter cell size. Report the median signal level and each transmitter's share of the covered area.",
]
        for p in prompts:
            result = agent.invoke({"messages": [{"role": "user", "content": p}]}, config=config)
            print(f"\n>>> {p}\n{result['messages'][-1].content}")
    