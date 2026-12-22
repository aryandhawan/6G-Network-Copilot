from fastapi import FastAPI,Request
from pydantic import BaseModel,Field
from agent import build_agent
from sqlalchemy.ext.asyncio import AsyncSession
from db import sessionLocal
from contextlib import asynccontextmanager
import os 
from dotenv import load_dotenv
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

load_dotenv(override=True)

class UserRequest(BaseModel):
    session_id: str = Field(..., description="Unique session identifier for the user.")
    messages: str = Field(..., description="List of messages from the user.")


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


@app.post('/chat')
async def chat(body: UserRequest, request: Request):
    agent = request.app.state.agent                    # read it back
    config = {"configurable": {"thread_id": body.session_id}}
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": body.messages}]},
        config=config,
    )
    return {"response": result["messages"][-1].content}