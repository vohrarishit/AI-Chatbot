from memory.postgres_store import get_store

with get_store() as store:
    print(store)