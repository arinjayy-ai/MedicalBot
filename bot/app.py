import streamlit as st

from retriever import retrieve

from llm import generate_answer

st.set_page_config(
    page_title="AI Medical Chatbot",
    layout="wide"
)

st.title(
    "🩺 AI Medical Chatbot"
)

st.write(
    "Powered by RAG + Pinecone + OpenAI"
)

query = st.text_input(
    "Ask Medical Question"
)

if st.button("Submit"):

    with st.spinner(
        "Searching Medical Encyclopedia..."
    ):

        docs = retrieve(query)

        context = "\n\n".join(docs)

        answer = generate_answer(
            query,
            context
        )

    st.subheader("Answer")

    st.write(answer)

    with st.expander(
        "Retrieved Context"
    ):

        st.write(context)