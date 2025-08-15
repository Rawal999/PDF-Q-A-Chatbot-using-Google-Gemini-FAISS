import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import base64
from datetime import datetime
import os 
from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

load_dotenv()



HARDCODED_GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return text_splitter.split_text(text)

def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=HARDCODED_GOOGLE_API_KEY
    )
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    return vector_store

def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details. 
    If the answer is not in the provided context just say, "answer is not available in the context", don't provide the wrong answer.
    
    Context:
    {context}
    Question:
    {question}
    Answer:
    """
    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.3,
        google_api_key=HARDCODED_GOOGLE_API_KEY
    )
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

def user_input(user_question, pdf_docs, conversation_history):
    if pdf_docs is None or len(pdf_docs) == 0:
        st.warning("Please upload PDF files before processing.")
        return

    text = get_pdf_text(pdf_docs)
    if not text.strip():
        st.warning("Uploaded PDFs are empty or unreadable.")
        return

    text_chunks = get_text_chunks(text)
    # Show chunking output
    st.markdown("### Text Chunks (for debugging)")
    for i, chunk in enumerate(text_chunks):
        st.markdown(f"**Chunk {i+1}:**")
        st.markdown(f"<div style='max-height:200px;overflow:auto;background:#f5f5f5;border:1px solid #ddd;padding:8px'>{chunk}</div>", unsafe_allow_html=True)  # Limit height for readability
    get_vector_store(text_chunks)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=HARDCODED_GOOGLE_API_KEY
    )
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(user_question)
    chain = get_conversational_chain()
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
    user_question_output = user_question
    response_output = response['output_text']
    pdf_names = [pdf.name for pdf in pdf_docs if hasattr(pdf, "name")]
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    conversation_history.append((user_question_output, response_output, timestamp, ", ".join(pdf_names)))

    
    st.markdown(f"**You asked:** {user_question_output}")
    st.markdown(f"**Answer:** {response_output}")

    # Displays previous history
    if len(conversation_history) > 1:
        st.markdown("---")
        st.markdown("#### Previous Q&A")
        for question, answer, timestamp, pdf_name in reversed(conversation_history[:-1]):
            st.markdown(f"**Q:** {question}")
            st.markdown(f"**A:** {answer}")
            st.markdown("")

    # Downloads conversation as CSV
    if len(st.session_state.conversation_history) > 0:
        df = pd.DataFrame(st.session_state.conversation_history, columns=["Question", "Answer", "Timestamp", "PDF Name"])
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="conversation_history.csv"><button>Download conversation history as CSV file</button></a>'
        st.sidebar.markdown(href, unsafe_allow_html=True)

def main():
    st.set_page_config(page_title="Chat with PDFs", page_icon=":books:")
    st.header("Chat with multiple PDFs")

    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []

    # Sidebar menu
    st.sidebar.title("Menu")
    col1, col2 = st.sidebar.columns(2)
    reset_button = col2.button("Reset")
    clear_button = col1.button("Rerun")

    pdf_docs = st.sidebar.file_uploader(
        "Upload your PDF Files and Click on the Submit & Process Button", 
        accept_multiple_files=True
    )

    if st.sidebar.button("Submit & Process"):
        if pdf_docs:
            st.success("Done")
        else:
            st.warning("Please upload PDF files before processing.")

    if reset_button:
        st.session_state.conversation_history = []
        st.session_state.user_question = None
        pdf_docs = None
    elif clear_button:
        if 'user_question' in st.session_state:
            st.warning("The previous query will be discarded.")
            st.session_state.user_question = ""
            if len(st.session_state.conversation_history) > 0:
                st.session_state.conversation_history.pop()
        else:
            st.warning("The question in the input will be queried again.")

    user_question = st.text_input("Ask a Question from the PDF Files")

    if user_question:
        user_input(user_question, pdf_docs, st.session_state.conversation_history)
        st.session_state.user_question = ""

if __name__ == "__main__":
    main()