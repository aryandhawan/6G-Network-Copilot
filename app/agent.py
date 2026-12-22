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

@tool(parse_docstring=True)
def run_radio_map(
    scene_name: str,
    transmitters: list[dict],
    threshold_db: float = -95.0,
    cell_size_m: float = 5.0,
) -> dict:
    """Run a 2D area coverage simulation (Sionna RT RadioMapSolver) for a scene and a set of transmitters.

    Use this for area-level coverage runs and transmitter placement runs. Do not use it for single-receiver multipath or delay questions; use run_paths for those.

    Result: a run summary dict with `scene`, `tx_count`, `radio_map_type`, `threshold_db`, `duration_ms`, and `mock: true` only if the simulator is unavailable. It does NOT contain dead-zone percentage, signal-level percentiles, heatmap files, or run IDs, so never state coverage figures. Report only what is returned: that the run completed, for which scene, transmitters, and threshold, and how long it took. If the result has an `error` key, report it plainly and propose one concrete fix.

    Args:
        scene_name: Scene name exactly as returned by list_scenes.
        transmitters: 1 to 8 transmitters. Each dict needs `name` (str) and `position` ([x, y, z] in meters). Optional `orientation` ([alpha, beta, gamma], radians, default [0, 0, 0]). Transmit power cannot be set yet.
        threshold_db: Coverage cutoff in dBm. Currently only echoed back in the result; no metric is computed from it yet.
        cell_size_m: Grid resolution in meters, between 2.0 and 25.0.
    """
    if not 2.0 <= cell_size_m <= 25.0:
        return {"error": "cell_size_m must be between 2.0 and 25.0 meters."}
    return _safe(lambda: engine.run_radio_map(
        scene_name,
        _to_tx(transmitters),
        cell_size=(cell_size_m, cell_size_m),
        threshold_db=threshold_db,
    ))

def _to_tx(specs: list[dict]) ->list[TxSpec]:
    if not 1<=len(specs)<=8:
        raise ValueError("1-8 transmitters required")
    out=[]
    for s in specs:
        pos=tuple(float(v) for v in s["position"])
        ori=tuple(float(v) for v in s.get("orientation", (0.0,0.0,0.0)))
        if len(pos)!=3 or len(ori)!=3:
            raise ValueError("position must be 3D, orientation 3D")
        out.append(TxSpec(name=s["name"], position=pos, orientation=ori))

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
def run_paths(
    scene_name: str,
    transmitters: list[dict],
    rx_pos: list[float],
    max_depth: int = 3,
) -> dict:
    """Run a point-to-point propagation path simulation (Sionna RT PathSolver) between the transmitters and one receiver position.

    Use this for questions about multipath or link behavior at a specific receiver coordinate. Do not use it for area coverage or heatmaps; use run_radio_map for those.

    Result: a run summary dict with `scene`, `rx_pos`, `paths_type`, `duration_ms`, and `mock: true` only if the simulator is unavailable. It does NOT contain path counts, path gains, delay spread, or line-of-sight status, so never state those figures. Report only that the run completed, for which scene and receiver position, and how long it took. If the result has an `error` key, report it plainly and propose one concrete fix.

    Args:
        scene_name: Scene name exactly as returned by list_scenes.
        transmitters: 1 to 8 transmitters. Each dict needs `name` (str) and `position` ([x, y, z] in meters). Optional `orientation` ([alpha, beta, gamma], radians, default [0, 0, 0]). Transmit power cannot be set yet.
        rx_pos: Receiver coordinate [x, y, z] in meters, exactly 3 values.
        max_depth: Maximum ray-bounce depth, between 1 and 5.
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
- run_radio_map: area-level coverage runs and transmitter placement runs.
- run_paths: point-to-point multipath runs between the transmitters and one receiver position.

What the tools currently return:
- Both simulation tools return a run summary only: scene, transmitter count (or receiver position), runtime, and the threshold or solver type. They do NOT return dead-zone percentages, signal-level percentiles, path counts, delay spread, line-of-sight status, heatmap files, or run IDs.
- If asked for any of those, say they are not available yet. Do not estimate or infer them.

Execution discipline:
- Keep parameters conservative: 1 to 8 transmitters, max_depth 1 to 5, cell size 2 to 25 meters. If a request is extreme or ambiguous, state the bounded values you are running or ask a brief clarifying question first.
- If a tool returns an "error" key, report it plainly, say which parameter likely caused it, and propose one concrete retry. Do not loop blindly.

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
        "thread_id":"007"}}
    
    result=agent.invoke({"messages":[{"role":"user","content":"what is my name"}]},config=config)
    print(result["messages"][-1].content)
