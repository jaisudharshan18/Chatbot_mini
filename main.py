import os
import warnings
import logging

# Suppress all HuggingFace / transformer noise before any imports
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_VERBOSITY"] = "warning"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

import certifi
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymongo import MongoClient
import gridfs
from dotenv import load_dotenv
from tempfile import NamedTemporaryFile

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, CSVLoader, Docx2txtLoader, UnstructuredPowerPointLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(override=True)

app = FastAPI(
    title="Gemini RAG Chatbot API",
    description="A chatbot API using Gemini, RAG with ChromaDB, and MongoDB for PDF storage. Navigate to /docs for Swagger UI.",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Connect to MongoDB
MONGODB_URI = os.getenv("MONGODB_URI")

client = None
db = None
fs = None
chat_collection = None

if MONGODB_URI and "your_mongodb_uri" not in MONGODB_URI and "<db_password>" not in MONGODB_URI:
    try:
        client = MongoClient(MONGODB_URI, tlsCAFile=certifi.where(), serverSelectionTimeoutMS=5000)
        # Actually verify the connection with a ping
        client.admin.command("ping")
        db = client["chatbot_db"]
        fs = gridfs.GridFS(db)
        chat_collection = db["chat_history"]
        print("✅ Connected to MongoDB successfully")
    except Exception as e:
        print(f"❌ MongoDB connection failed: {e}")
        client = None

# Setup Gemini & Vectors
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

llm = None
embeddings = None
vectorstore = None

if GEMINI_API_KEY and GEMINI_API_KEY != "":
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=GEMINI_API_KEY)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", model_kwargs={"device": "cpu"})
    vectorstore = Chroma(embedding_function=embeddings, persist_directory="./chroma_db")

class ChatRequest(BaseModel):
    message: str

@app.post("/upload", summary="Upload a document file")
async def upload_doc(file: UploadFile = File(...)):
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    
    allowed_exts = {".pdf", ".txt", ".csv", ".docx", ".pptx", ".ppt"}
    if ext not in allowed_exts:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}. Allowed: PDF, TXT, CSV, DOCX, PPTX.")
    
    if llm is None or vectorstore is None:
        raise HTTPException(status_code=500, detail=f"Setup failed. llm_exists={bool(llm)}, vectorstore_exists={bool(vectorstore)}, GEMINI_KEY_set={bool(GEMINI_API_KEY)}")
        
    content = await file.read()
    file_id = None
    mongo_error = None

    if fs is not None:
        try:
            file_id = fs.put(content, filename=filename, content_type=file.content_type)
            print(f"✅ Saved to MongoDB GridFS: {file_id}")
        except Exception as e:
            mongo_error = str(e)
            print(f"❌ MongoDB GridFS save failed: {e}")
    
    with NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        if ext == ".pdf":
            loader = PyPDFLoader(tmp_path)
        elif ext == ".txt":
            loader = TextLoader(tmp_path, encoding="utf-8")
        elif ext == ".csv":
            loader = CSVLoader(tmp_path)
        elif ext == ".docx":
            loader = Docx2txtLoader(tmp_path)
        elif ext in [".ppt", ".pptx"]:
            loader = UnstructuredPowerPointLoader(tmp_path)
        else:
            raise ValueError(f"No loader for {ext}")
            
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        
        # Filter out empty chunks
        valid_chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
        
        if not valid_chunks:
            raise HTTPException(status_code=400, detail="Could not extract any text from the document. It might be scanned, empty, or an image.")

        # Clear existing knowledge base so it only answers based on the latest uploaded PDF
        existing_ids = vectorstore.get()["ids"]
        if existing_ids:
            vectorstore.delete(existing_ids)
            
        vectorstore.add_documents(valid_chunks)
    finally:
        os.remove(tmp_path)

    mongo_status = str(file_id) if file_id else (f"MongoDB save failed: {mongo_error}" if mongo_error else "MongoDB not connected")
    return {"message": f"Successfully uploaded {file.filename} and processed for RAG.", "mongodb": mongo_status}

@app.post("/chat", summary="Chat with the Bot")
async def chat(request: ChatRequest):
    if llm is None or vectorstore is None:
        raise HTTPException(status_code=500, detail="Gemini API is not configured. Please set GEMINI_API_KEY.")
        
    user_message = request.message
    
    if chat_collection is not None:
        chat_collection.insert_one({"role": "user", "message": user_message})

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    system_prompt = (
        "You are a friendly, lively, and conversational AI assistant! "
        "You love to chat normally, respond to greetings like 'hi' or 'how are you', and make the user feel welcome! "
        "When the user asks specific questions about an uploaded document, carefully use the retrieved context below to answer them. "
        "If the context doesn't have the answer to a document-specific question, let them know, but feel free to answer general knowledge questions or chat casually!"
        "\n\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
        
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    try:
        response = await rag_chain.ainvoke(user_message)
        ai_message = response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error from GenAI: {str(e)}")
        
    if chat_collection is not None:
        chat_collection.insert_one({"role": "ai", "message": ai_message})
        
    return {"reply": ai_message}

# Serve frontend — must be defined BEFORE mounting static files
@app.get("/", response_class=HTMLResponse, summary="Serve Chat Interface")
def get_frontend():
    try:
        with open("static/index.html", "r", encoding="utf-8") as f:
            return f.read()
    except:
        return "<h1>Frontend Error</h1><p>index.html not found in static folder.</p>"

# Mount static folder LAST — after all API routes and page routes
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
