
import streamlit as st
import chromadb
from openai import OpenAI
from dotenv import load_dotenv
import os



load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

st.set_page_config(
    page_title="AgentEval RAG",
    page_icon="🤖"
)

st.title("🤖 AgentEval - RAG Assistant")
st.write("Ask questions about system incidents.")

# ChromaDB bağlantısı
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_collection("docs")

# Kullanıcı sorusu
question = st.text_input("Enter your question:")

if st.button("Ask"):

    if not question:
        st.warning("Please enter a question.")

    elif not api_key:
        st.error("OpenRouter API key not found in .env")

    else:
        with st.spinner("Searching and generating answer..."):

            # İlgili belgeleri getir
            result = collection.query(
                query_texts=[question],
                n_results=5
            )

            documents = result["documents"][0]
            metadatas = result["metadatas"][0]
            ids = result["ids"][0]

            context = "\n\n".join(documents)

            prompt = f"""
            Answer using only the information below.
            If the answer is not available, say so.
            Do not invent information.

            Context:
            {context}

            Question:
            {question}
            """

            # OpenRouter bağlantısı
            llm = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=api_key
            )

            response = llm.chat.completions.create(
                model="openai/gpt-4o-mini",
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            answer = response.choices[0].message.content

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved Sources")

        for i, (doc, meta, chunk_id) in enumerate(
            zip(documents, metadatas, ids), 1
        ):
            with st.expander(f"Source {i}: {meta['title']}"):
                st.write("Chunk ID:", chunk_id)
                st.write("Document Type:", meta["doc_type"])
                st.write(doc)
