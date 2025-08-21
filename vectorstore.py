from __future__ import annotations
import os, time
from typing import List
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.schema import Document
from config import load_keys

# Pinecone serverless client
from pinecone import Pinecone, ServerlessSpec

load_keys()

EMB = OpenAIEmbeddings()

DEFAULT_DOCS = [
    "Business hours: We are open 9am–6pm Monday through Friday.",
    "Password reset: Click 'Forgot Password' on the login page and follow the email instructions.",
    "Refund policy: Full refund within 30 days with a valid receipt.",
    "Support contact: Email support@yourco.com for issues not covered in FAQs.",
]


def _ensure_index(pc: Pinecone, index_name: str) -> None:
    """Create index if missing (1536 dims = OpenAI text-embedding-3-small)."""
    idx_names = [i["name"] for i in pc.list_indexes()]
    if index_name not in idx_names:
        pc.create_index(
            name=index_name,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # small wait until ready
        for _ in range(30):
            time.sleep(1)
            if index_name in [i["name"] for i in pc.list_indexes()]:
                break


def get_vectorstore(index_name: str | None = None) -> PineconeVectorStore:
    index_name = index_name or os.getenv("PINECONE_INDEX_NAME")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    _ensure_index(pc, index_name)
    return PineconeVectorStore(index_name=index_name, embedding=EMB)


def ingest_faqs(extra_texts: List[str] | None = None) -> None:
    vs = get_vectorstore()
    texts = DEFAULT_DOCS + (extra_texts or [])
    docs = [Document(page_content=t) for t in texts]
    vs.add_documents(docs)


def get_retriever(k: int = 4):
    vs = get_vectorstore()
    return vs.as_retriever(search_kwargs={"k": k})
