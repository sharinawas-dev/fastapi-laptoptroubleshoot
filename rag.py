from fastapi import FastAPI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings

import os
import dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")




loader = PyPDFLoader("dell_latitude_5420_troubleshooting_demo.pdf")
pages = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100
)
chunks = splitter.split_documents(pages)
# Step 1: Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100
)

chunks = splitter.split_documents(pages)

# Step 2: Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GEMINI_API_KEY
)

# Step 3: Store embeddings in FAISS
db = FAISS.from_documents(chunks, embeddings)

# Step 4: Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY
)

# Step 5: Create prompt template
prompt = ChatPromptTemplate.from_template("""
You are a laptop troubleshooting assistant.

Answer using only the context provided below.

If the answer is not available in the context, say:
"I could not find that information in the manual."

Context:
{context}

Question:
{question}

Give a clear, easy-to-understand answer.
""")

# Step 6: Define question-answer function
def ask_question(question):

    # Search FAISS for relevant chunks
    results = db.similarity_search(question, k=4)

    # Combine retrieved text
    context = "\n\n".join(
        doc.page_content for doc in results
    )

    # Prepare prompt
    messages = prompt.format_messages(
        context=context,
        question=question
    )

    # Ask LLM
    response = llm.invoke(messages)

    # Display answer
    print("ANSWER:\n")
    print(response.content)

    # Display source pages
    print("\nSOURCES:\n")

    for doc in results:
        print("Page:", doc.metadata.get("page", 0) + 1)
        print(doc.page_content[:200])
        print("-" * 40)

    return response.content


# Step 7: Create FastAPI application
app = FastAPI(title="Laptop Troubleshooting API")


@app.get("/")
def home():
    return {"message": "LAPTOP RAG API is running"}


@app.get("/ask")
def ask(question: str):
    return {
        "question": question,
        "answer": ask_question(question)
    }