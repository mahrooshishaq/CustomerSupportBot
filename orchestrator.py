import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

# Load environment variables
load_dotenv()

# Initialize Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME")  # match your .env
if not index_name:
    raise ValueError("❌ PINECONE_INDEX_NAME is not set in .env")

# Setup embeddings + vectorstore
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = PineconeVectorStore.from_existing_index(index_name, embeddings)

# Convert into retriever
retriever = vectorstore.as_retriever()

# LLM
llm = ChatOpenAI(model="gpt-4o-mini")

# Prompt
FINAL_SYSTEM = """You are a helpful customer support assistant.
Always use the retrieved context to answer the user’s question.
If the answer is not found in the context, just say:
"I don’t know the answer to that yet."
Do not make up answers."""

FINAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", FINAL_SYSTEM),
        MessagesPlaceholder("history"),
        ("human", "{input}"),
        ("system", "Context:\n{context}"),  # retrieved Pinecone docs
    ]
)

# Build chain: retrieval → prompt → llm
chain = (
    {
        "context": lambda x: retriever.invoke(
            x["input"]
        ),  # only send input to retriever
        "history": lambda x: x.get("history", []),  # keep chat history
        "input": lambda x: x["input"],  # user input
    }
    | FINAL_PROMPT
    | llm
)


# ✅ New function for Streamlit
def run_customer_support(user_input: str, session_id: str = None, history=None) -> str:
    if history is None:
        history = []

    response = chain.invoke(
        {
            "history": history,
            "input": user_input,
        }
    )

    return response.content


# ✅ CLI mode (optional)
if __name__ == "__main__":
    print("🤖 Customer Support Bot (type 'quit' to exit)\n")

    chat_history = []

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "exit"]:
            break

        reply = run_customer_support(user_input, history=chat_history)
        print("Bot:", reply)

        # Append to memory
        chat_history.append(("human", user_input))
        chat_history.append(("assistant", reply))
