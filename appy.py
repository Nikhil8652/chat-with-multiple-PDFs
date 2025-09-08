import streamlit as st
import io
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from gtts import gTTS
import tempfile

# ------------------ Load environment ------------------
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY")) # type: ignore

# ------------------ PDF Handling ------------------
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_bytes = pdf.read()
        pdf_reader = PdfReader(io.BytesIO(pdf_bytes))
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks = text_splitter.split_text(text)
    return chunks

# ------------------ Vector Store ------------------
def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

# ------------------ QA Chain ------------------
def get_conversational_chain():
    prompt_template = """Answer the question as detailed as possible from the provided context.
    If the answer is not in the context, reply: "answer is not available in the context".
    
    Context: {context}
    Question: {question}
    
    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

# ------------------ TTS Function ------------------
def speak_text(reply_text):
    tts = gTTS(text=reply_text, lang='en')
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(tmp_file.name)
    st.audio(tmp_file.name, format="audio/mp3")

# ------------------ User Query ------------------
def generate_reply(user_question):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(user_question)

    chain = get_conversational_chain()
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
    reply_text = response["output_text"]

    # Store in session_state
    st.session_state["reply_text"] = reply_text
    st.session_state["user_question"] = user_question

# ------------------ Streamlit App ------------------
def main():
    st.set_page_config(page_title="Chat with multiple PDFs", page_icon=":books:")
    st.header("Chat with multiple PDFs :books:")

    # Initialize session state
    if "reply_text" not in st.session_state:
        st.session_state["reply_text"] = ""
    if "user_question" not in st.session_state:
        st.session_state["user_question"] = ""

    # ------------------ User Input ------------------
    user_question = st.text_input("Ask a question about your documents:", st.session_state["user_question"])

    if st.button("Submit Question") and user_question:
        generate_reply(user_question)

    # ------------------ Display Reply ------------------
    if st.session_state["reply_text"]:
        st.write("Reply:", st.session_state["reply_text"])
        if st.button("🔊 Read Aloud"):
            speak_text(st.session_state["reply_text"])

    # ------------------ Sidebar PDF Upload ------------------
    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader("Upload your PDF files", accept_multiple_files=True)
        if st.button("Submit & Process") and pdf_docs:
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                st.success("PDFs processed and indexed successfully!")

if __name__ == "__main__":
    main()
