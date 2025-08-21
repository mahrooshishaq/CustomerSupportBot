import os
from dotenv import load_dotenv
from pinecone import Pinecone

# Load API keys from .env
load_dotenv()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# Replace with your actual index name
INDEX_NAME = "customer-support-bot"

# Connect to index
index = pc.Index(INDEX_NAME)

print(f"🔍 Connected to Pinecone index: {INDEX_NAME}")

# Show index stats
stats = index.describe_index_stats()
print("\n📊 Index stats:", stats)

# Get all vector IDs per namespace
for namespace, ns_data in stats["namespaces"].items():
    count = ns_data["vector_count"]
    print(f"\n📂 Namespace '{namespace}' has {count} vectors.")

    if count == 0:
        continue

    # If too many, limit for readability
    if count > 50:
        print("⚠️ Too many vectors, showing first 50 only.")
        count = 50

    # Fetch vectors in batches (here just first N)
    ids = [str(i) for i in range(count)]
    response = index.fetch(ids=ids, namespace=namespace)

    for vid, vdata in response.vectors.items():
        text = vdata.metadata.get("text", "❌ No text metadata")
        print(f"\n🆔 ID: {vid}")
        print(f"📄 Text: {text[:500]}")  # preview first 500 chars
