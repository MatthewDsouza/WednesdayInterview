import requests
import os
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import uuid

load_dotenv()

# Initialize Embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# Initialize Pinecone
pc = Pinecone()
INDEX_NAME = "website-data"
# Create index if not exists
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,  # OpenAI embedding size
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)

def fetch_website_text(url: str) -> str:
    """Fetch and clean text from a webpage."""
    response = requests.get(url)
    soup = BeautifulSoup(response.text, "html.parser")

    # Remove script, style, and nav tags
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = " ".join(soup.get_text().split())
    return text

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    """
    Break text into chunks with overlap.
    Example: chunk_size = 1000, overlap = 200
    First chunk: 0 - 1000
    Second chunk: 800 - 1800
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap  # Move back by overlap

    return chunks

# chunks = chunk_text(content, chunk_size=1000, overlap=200)

def store_in_pinecone(url: str):
    """Fetch URL, embed text, and store in Pinecone."""
    print(f"Fetching content from {url} ...")
    content = fetch_website_text(url)

    if not content.strip():
        print("No readable text found!")
        return

    # chunks = chunk_text(content)
    chunks = chunk_text(content, chunk_size=1000, overlap=200)


    vectors = []
    for chunk in chunks:
        vector = embeddings.embed_query(chunk)
        vectors.append({
            "id": str(uuid.uuid4()),
            "values": vector,
            "metadata": {
                "url": url,
                "text": chunk
            }
        })

    print("Storing in Pinecone ...")
    index.upsert(vectors)
    print("✅ Successfully saved!")


# --------------- MAIN ---------------
if __name__ == "__main__":
    user_url = input("Enter website URL: ")
    store_in_pinecone(user_url)
