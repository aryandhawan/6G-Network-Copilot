from fastapi import FastAPI,Request,HTTPException
from pydantic import BaseModel,Field
from agent import build_agent
from sqlalchemy.ext.asyncio import AsyncSession
from db import sessionLocal
from contextlib import asynccontextmanager
import os 
from dotenv import load_dotenv
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
import re
from fastapi.responses import FileResponse
import json

load_dotenv(override=True)

ARTIFACTS_DIR=os.getenv('ARTIFACTS_DIR')

class UserRequest(BaseModel):
    session_id: str = Field(..., description="Unique session identifier for the user.")
    messages: str = Field(..., description="List of messages from the user.")

class ArtifactRef(BaseModel):
    id: str
    url: str

class ChatResponse(BaseModel):
    response: str
    artifacts: list[ArtifactRef]=[]


@asynccontextmanager
async def lifespan(app):
    async with AsyncPostgresSaver.from_conn_string(os.getenv('DB_URI')) as checkpointer:
        await checkpointer.setup()
        app.state.agent = build_agent(checkpointer)
        yield

app=FastAPI(title="Network Copilot",lifespan=lifespan)

async def get_session():
    async with AsyncSession(sessionLocal()) as session:
        yield session

@app.get("/health")
def health():
    return {"status":"ok",
            "code":200}


@app.post('/chat',response_model=ChatResponse)
async def chat(body: UserRequest, request: Request):
    agent = request.app.state.agent                    # read it back
    if not body.session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
    config = {"configurable": {"thread_id": body.session_id}}
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": body.messages}]},
        config=config,
    )

    msgs=result['messages']

    last_user=max(i for i,m in enumerate(msgs) if m.type=='human')
    artifacts=[]

    for m in msgs[last_user+1:]:
        if m.type=='tool' and m.name=='run_radio_map':
            try:
                data=json.loads(m.content)
            except (TypeError,ValueError):
                continue
            artifact_id=data.get("artifact_id")
            if artifact_id:
                artifacts.append(ArtifactRef(id=artifact_id,url=f"/artifacts/{artifact_id}"))
    return {"response":msgs[-1].content,"artifacts":artifacts}

@app.get('/artifacts/{artifact_id}')
def get_artifact(artifact_id: str):
    path = os.path.join(ARTIFACTS_DIR, f"{artifact_id}.png")
    if re.fullmatch(r"[0-9a-f]{32}", artifact_id) and os.path.isfile(path):
        return FileResponse(path, media_type="image/png")
    raise HTTPException(status_code=404, detail="Couldn't find the Artifact ID")