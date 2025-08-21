import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

print("🔍 Indexes in your Pinecone project:")
for idx in pc.list_indexes():
    print(" -", idx["name"])
