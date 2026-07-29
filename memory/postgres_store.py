import os

from dotenv import load_dotenv
from langgraph.store.postgres import PostgresStore

load_dotenv()

DB_URI = os.getenv("POSTGRES_URI")


def get_store():
    return PostgresStore.from_conn_string(DB_URI)