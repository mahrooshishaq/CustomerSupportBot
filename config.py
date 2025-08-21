import os
from dotenv import load_dotenv

REQUIRED_VARS = ["OPENAI_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX_NAME"]


def load_keys() -> None:
    load_dotenv()
    missing = [k for k in REQUIRED_VARS if not os.getenv(k)]
    if missing:
        raise ValueError(
            f"Missing required env vars: {', '.join(missing)}. "
            "Put them in a .env file at the project root."
        )
