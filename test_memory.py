from langchain_core.messages import SystemMessage, HumanMessage

from memory.memory_extractor import memory_extractor
from memory.memory_prompt import MEMORY_PROMPT

existing_memories = """
User's name is Ravi.
"""

result = memory_extractor.invoke(
    [
        SystemMessage(
            content=MEMORY_PROMPT.format(
                existing_memories=existing_memories
            )
        ),
        HumanMessage(
            content="I love Python and I am preparing for placements."
        ),
    ]
)

print(result)