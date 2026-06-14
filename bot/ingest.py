import os

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

import langchain_pinecone

from langchain_pinecone import PineconeVectorStore

from sentence_transformers import SentenceTransformer

from pinecone import Pinecone

load_dotenv()

PINECONE_API_KEY=os.getenv("PINECONE_API_KEY")
INDEX_NAME=os.getenv("PINECONE_INDEX_NAME")
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key=PINECONE_API_KEY)

if "med2" not in pc.list_indexes().names():
    pc.create_index(
        name="med2",
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

index = pc.Index(INDEX_NAME)

loader = PyPDFLoader(
    "data/book.pdf"
)

documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

docs = text_splitter.split_documents(
    documents
)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

texts = [doc.page_content for doc in docs]

embeddings = model.encode(
    texts,
    show_progress_bar=True
)

vectors=[]

for i, emb in enumerate(embeddings):

    vectors.append(
        (
            str(i),
            emb.tolist(),
            {"text": texts[i]}
        )
    )

batch_size=100

for i in range(0, len(vectors), batch_size):

    batch = vectors[i:i+batch_size]

    index.upsert(batch)

print("Data Stored Successfully")