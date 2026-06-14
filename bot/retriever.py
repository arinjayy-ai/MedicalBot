import os

from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer

from pinecone import Pinecone

load_dotenv()

PINECONE_API_KEY=os.getenv(
    "PINECONE_API_KEY"
)

INDEX_NAME=os.getenv(
    "PINECONE_INDEX_NAME"
)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

pc = Pinecone(
    api_key=PINECONE_API_KEY
)

index = pc.Index(INDEX_NAME)

def retrieve(query, top_k=5):

    query_embedding = model.encode(
        query
    ).tolist()

    result = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    docs=[]

    for match in result["matches"]:

        docs.append(
            match["metadata"]["text"]
        )

    return docs