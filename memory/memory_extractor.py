from typing import List

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_mistralai import ChatMistralAI
import os
load_dotenv()

memory_llm = ChatMistralAI(
    model="codestral-latest",
    api_key=os.getenv("MISTRAL_API_KEY"),
    max_retries=3,
    temperature=0
)


class MemoryItem(BaseModel):
    text: str = Field(
        description="A single atomic memory about the user."
    )

    is_new: bool = Field(
        description="True if this memory is new."
    )

class MemoryDecision(BaseModel):
    should_write: bool

    memories: List[MemoryItem] = Field(
        default_factory=list
    )

memory_extractor = memory_llm.with_structured_output(MemoryDecision)



