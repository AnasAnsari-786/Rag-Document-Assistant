import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.title("🤖 AI Document Assistant")
st.write("PDF upload karo aur koi bhi sawal poocho!")

# PDF Upload
uploaded_file = st.file_uploader("PDF choose karo", type="pdf")

if uploaded_file:
    st.success("PDF upload ho gayi!")
    
    # Sawal input
    question = st.text_input("Apna sawal likho:")
    
    if st.button("Poocho"):
        if question:
            with st.spinner("Soch raha hoon..."):
                
                # Temp file me save karo
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
                    f.write(uploaded_file.read())
                    temp_path = f.name
                
                # RAG Pipeline
                loader = PyPDFLoader(temp_path)
                pages = loader.load()
                
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=100
                )
                chunks = splitter.split_documents(pages)
                
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
                vectorstore = FAISS.from_documents(chunks, embeddings)
                
                llm = ChatGroq(
                    api_key=os.getenv("GROQ_API_KEY"),
                    model="llama-3.3-70b-versatile"
                )
                
                prompt = ChatPromptTemplate.from_messages([
                    ("system", """Tu ek helpful assistant hai.
Sirf neeche diye gaye context ke basis par jawab do.
Context: {context}"""),
                    ("human", "{question}")
                ])
                
                chain = prompt | llm
                
                relevant_chunks = vectorstore.similarity_search(question, k=3)
                context = "\n".join([doc.page_content for doc in relevant_chunks])
                
                response = chain.invoke({
                    "context": context,
                    "question": question
                })
                
                # Answer dikhao
                st.subheader("Answer:")
                st.write(response.content)
                
                # Cleanup
                os.unlink(temp_path)
        else:
            st.warning("Pehle sawal likho!")