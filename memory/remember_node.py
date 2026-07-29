from langchain_core.messages import SystemMessage

from memory.memory_extractor import memory_extractor
from memory.memory_prompt import MEMORY_PROMPT
from memory.repository import get_memories, save_memory


def remember_node(state, config=None):
    user_id = config["configurable"]["user_id"]

    messages = state["messages"]
    last_user_message = messages[-1].content

    # Load existing memories
    existing = get_memories(user_id)

    existing_memory_text = "\n".join(
        item.value["text"] for item in existing
    )

    # Ask the LLM if anything should be remembered
    result = memory_extractor.invoke(
        [
            SystemMessage(
                content=MEMORY_PROMPT.format(
                    existing_memories=existing_memory_text
                )
            ),
            {
                "role": "user",
                "content": last_user_message,
            },
        ]
    )

    # Save only new memories
    if result.should_write:
        for memory in result.memories:
            if memory.is_new:
                save_memory(user_id, memory.text)

    print(get_memories(user_id))
    return {}
