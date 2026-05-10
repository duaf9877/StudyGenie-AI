import streamlit as st # type: ignore
import os

from pdf_reader import extract_text_from_pdf
from rag import create_vector_store, ask_question

st.set_page_config(page_title="StudyGenie AI")

st.title("📚 StudyGenie AI")
st.subheader("Your AI Study Assistant")

uploaded_file = st.file_uploader(
    "Upload your PDF notes",
    type="pdf"
)

if uploaded_file:

    save_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF Uploaded Successfully")

    with st.spinner("Extracting Text..."):

        text = extract_text_from_pdf(save_path)

    with st.spinner("Creating AI Knowledge Base..."):

        create_vector_store(text)

    st.success("AI Ready!")

    question = st.text_input(
        "Ask a question from your notes"
    )

    if question:

        with st.spinner("Thinking..."):

            answer = ask_question(question)

        st.write("### Answer")
        st.write(answer)
        st.write("DEBUG TEXT:", text[:500])
        st.write("TEXT LENGTH:", len(text))