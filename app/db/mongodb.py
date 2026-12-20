import logging
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class MongoDBManager:
    client: Optional[AsyncIOMotorClient] = None
    db: Optional[AsyncIOMotorDatabase] = None


mongodb = MongoDBManager()


async def connect_to_mongo() -> None:
    settings = get_settings()
    logger.info("Connecting to MongoDB Atlas...")
    mongodb.client = AsyncIOMotorClient(
        settings.MONGODB_URI,
        serverSelectionTimeoutMS=5000,
    )
    mongodb.db = mongodb.client[settings.MONGODB_DB_NAME]
    await ensure_indexes(mongodb.db)
    logger.info("Connected to MongoDB database '%s' and ensured indexes.", settings.MONGODB_DB_NAME)


async def close_mongo_connection() -> None:
    if mongodb.client is not None:
        mongodb.client.close()
        mongodb.client = None
        mongodb.db = None
        logger.info("Closed MongoDB connection.")


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    # 1. users: unique index on email
    await db["users"].create_index([("email", ASCENDING)], unique=True, name="uniq_users_email")

    # 2. goals: index on { user_id: 1, is_active: 1 }
    await db["goals"].create_index(
        [("user_id", ASCENDING), ("is_active", ASCENDING)],
        name="idx_goals_user_active",
    )

    # 3. daily_logs: unique compound index on { user_id: 1, date: 1 }
    await db["daily_logs"].create_index(
        [("user_id", ASCENDING), ("date", ASCENDING)],
        unique=True,
        name="uniq_daily_logs_user_date",
    )
    # Helpful index for history pagination sorted newest first
    await db["daily_logs"].create_index(
        [("user_id", ASCENDING), ("date", DESCENDING)],
        name="idx_daily_logs_user_date_desc",
    )


def get_database() -> AsyncIOMotorDatabase:
    if mongodb.db is None:
        raise RuntimeError("Database connection is not initialized.")
    return mongodb.db
