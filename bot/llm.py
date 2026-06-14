import os

from dotenv import load_dotenv

from openai import OpenAI

load_dotenv()

"""client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)"""
from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="google/flan-t5-base"
)
from transformers import pipeline

generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)

def generate_answer(question, context):

    prompt = f"""You are an expert medical assistant.

Answer only using the context.

If answer not present,
say:

"I could not find that information in the medical encyclopedia."

Context:
{context}

Question:
{question}

Answer:
"""

    result = generator(
        prompt,
        max_length=256,
        do_sample=False
    )

    return result[0]["generated_text"]

