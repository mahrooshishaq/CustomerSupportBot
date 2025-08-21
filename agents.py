from __future__ import annotations
import re
from typing import List
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.schema import Document

from tools import TOOLS
from vectorstore import get_retriever
from config import load_keys

load_keys()
LLM = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# -------- FAQ Agent (retrieval + chain) --------
FAQ_SYSTEM = (
    "You are the FAQ Agent. Answer ONLY using the provided context. "
    "If the answer is not in context, say you don't know and suggest contacting support."
)
FAQ_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", FAQ_SYSTEM),
        ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer succinctly."),
    ]
)


def _join(docs: List[Document]) -> str:
    return "\n\n".join(d.page_content for d in docs) if docs else "(no context)"


retriever = get_retriever(k=4)

FAQ_CHAIN = (
    {"context": retriever | RunnableLambda(_join), "question": RunnablePassthrough()}
    | FAQ_PROMPT
    | LLM
    | StrOutputParser()
)


def run_faq(question: str) -> str:
    return FAQ_CHAIN.invoke(question)


# -------- API Agent (tools + agent executor) --------
API_SYSTEM = (
    "You are the API Agent. If the user asks about weather or stocks, call the right tool. "
    "Otherwise, explain you only handle weather/stocks."
)
API_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", API_SYSTEM),
        ("human", "Task: {input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ]
)
API_AGENT = create_tool_calling_agent(LLM, TOOLS, API_PROMPT)
API_EXEC = AgentExecutor(agent=API_AGENT, tools=TOOLS, verbose=True)


def run_api(task: str) -> str:
    return API_EXEC.invoke({"input": task})["output"]


# -------- Summarizer (style + bullets) --------
SUM_SYSTEM = (
    "You are the Summarization Agent. Rewrite the draft reply in a friendly, concise tone. "
    "If the user asked for N bullets, output exactly N bullets. Otherwise, use a short paragraph."
)
SUM_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SUM_SYSTEM),
        ("human", "User request: {request}\n\nDraft reply to polish:\n{draft}"),
    ]
)
SUM_CHAIN = SUM_PROMPT | LLM | StrOutputParser()


def extract_bullet_n(request: str) -> int | None:
    m = re.search(
        r"\b(\d+)\s*(bullet|bullets|point|points|item|items)\b", request.lower()
    )
    return int(m.group(1)) if m else None


def run_sum(request: str, draft: str) -> str:
    return SUM_CHAIN.invoke({"request": request, "draft": draft})
