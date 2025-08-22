## Customer Support Multi‑Agent Chatbot

A Streamlit-based customer support chatbot that answers questions using a Pinecone-backed FAQ knowledge base. It retrieves relevant FAQ chunks and uses OpenAI to generate concise answers.

## Quick start (clone → setup → run)
1) Clone the repository
```bash
git clone https://github.com/your-org/CustomerSupportBot.git
cd CustomerSupportBot
```

2) Create a virtual environment and install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

3) Create a .env file (not committed to git)
Use the exact Pinecone cloud and region used by this project: cloud=aws, region=us-east-1. Also set the index name to the project’s default so ingestion and retrieval stay consistent.
```bash
cat > .env << 'EOF'
OPENAI_API_KEY=sk-your-openai-key
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX_NAME=customer-support-bot
# For documentation/reference; this project uses these values in code
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
EOF
```

4) Seed the knowledge base (how it’s done in this project)
- The file `ingest_faqs.py` creates (if missing) a Pinecone Serverless index named `customer-support-bot` with dimension 1536 using `ServerlessSpec(cloud="aws", region="us-east-1")`.
- It builds embeddings with OpenAI `text-embedding-3-small`, splits FAQ Q&A into chunks, and writes them to Pinecone via LangChain’s `PineconeVectorStore`.
- The Streamlit app (`app.py`) also calls `ingest_faqs.main()` automatically the first time it runs in a session, so you can either run ingestion manually or simply start the app once.

Manual ingestion (optional):
```bash
python ingest_faqs.py
```

5) Run the chatbot (Streamlit)
```bash
streamlit run app.py
```

6) Test retrieval (sanity check)
```bash
python test_retrieval.py
```

### What can I ask?
- **FAQ questions**: “What are your business hours?”, “Do you offer refunds?”, “How can I contact support?”
- **Short summaries**: “Refund policy in 3 bullets”, “Business hours in 2 points”
- **Demo tool queries** (wired in code, optional for UI): “Weather in Lahore”, “AAPL price”

![Screenshot](Screenshot.png)

