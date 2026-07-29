memory_db = {}

def get_memories(user_id):
    return memory_db.get(user_id, [])

def save_memory(user_id, memory):
    if user_id not in memory_db:
        memory_db[user_id] = []

    if memory not in memory_db[user_id]:
        memory_db[user_id].append(memory)