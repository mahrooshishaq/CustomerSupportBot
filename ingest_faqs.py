# ingest_faqs.py
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec


def main():
    # --- Load environment ---
    load_dotenv()

    # --- Init Pinecone client ---
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    index_name = "customer-support-bot"

    # Create index if it doesn’t exist
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=1536,  # matches OpenAI embedding size
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"✅ Created new index: {index_name}")
    else:
        print(f"ℹ️ Using existing index: {index_name}")

    # --- Connect LangChain VectorStore ---
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings,
    )

    # --- Define richer FAQ dataset ---
    faqs = [
        {
            "question": "What are your business hours?",
            "answer": "We are open 9 AM – 5 PM, Monday through Friday. We are closed on weekends and major public holidays.",
        },
        {
            "question": "Do you open on Saturdays?",
            "answer": "No, we are closed on Saturdays and Sundays. Support tickets submitted over the weekend will be reviewed on Monday morning.",
        },
        {
            "question": "Where are you located?",
            "answer": "Our main office is located in San Francisco, but we also provide remote support for customers worldwide.",
        },
        {
            "question": "How can I contact support?",
            "answer": "You can reach our support team via email at support@example.com, or call us at (555) 123-4567 during business hours.",
        },
        {
            "question": "What services do you provide?",
            "answer": "We provide technical support, customer onboarding, and product training. We also have premium support packages for enterprise clients.",
        },
        {
            "question": "Do you offer refunds?",
            "answer": "Yes, we offer a 30-day money-back guarantee on all subscription plans. Refunds are processed within 5–7 business days.",
        },
    ]

    # --- Convert into Q&A strings ---
    texts = [f"Q: {f['question']}\nA: {f['answer']}" for f in faqs]

    # --- Split long answers into chunks ---
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    docs = splitter.create_documents(texts)

    # --- Store in Pinecone ---
    vectorstore.add_documents(docs)
    print(f"✅ Ingestion complete! {len(docs)} chunks stored in Pinecone.")


if __name__ == "__main__":
    main()
