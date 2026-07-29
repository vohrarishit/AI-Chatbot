from memory.repository import save_memory, get_memories

save_memory(
    "ravi",
    "User likes Python"
)

memories = get_memories("ravi")

for memory in memories:
    print(memory)