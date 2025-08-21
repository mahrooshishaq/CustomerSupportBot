# test_retrieval.py
import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = PineconeVectorStore(
    index=pc.Index(index_name), embedding=embeddings, text_key="text"
)

query = "What are your business hours?"
results = vectorstore.similarity_search(query, k=2)

for res in results:
    print(res.page_content)
