import uuid

from memory.postgres_store import get_store


def save_memory(user_id: str, memory: str):
    namespace = ("user", user_id, "details")

    with get_store() as store:
        store.setup()

        store.put(
            namespace=namespace,
            key=str(uuid.uuid4()),
            value={"text": memory},
        )


def get_memories(user_id: str):
    namespace = ("user", user_id, "details")

    with get_store() as store:
        items = store.search(namespace)

    return items