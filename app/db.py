import os
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.ext.asyncio import create_async_engine,AsyncSession,async_sessionmaker
from dotenv import load_dotenv
from models import *
load_dotenv()
from base import Base
import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


DATABASE_URL = os.getenv(
    "DATABASE_URL",
)

engine=create_async_engine(DATABASE_URL,echo=True,pool_size=5)

sessionLocal=async_sessionmaker(engine,expire_on_commit=False)

async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)