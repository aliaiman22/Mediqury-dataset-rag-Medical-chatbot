# Install required packages (uncomment and run this cell first if needed)
!pip install -q pandas gradio faiss-cpu sentence-transformers groq

import os
import faiss
import gradio as gr
import numpy as np
import pandas as pd
from datetime import datetime
from google.colab import files

from sentence_transformers import SentenceTransformer
from groq import Groq

# ==============================
# CONFIG
# ==============================
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
TOP_K = 3

# Prompt for GROQ API Key in Colab (since env vars aren't set)
GROQ_API_KEY = input("Enter your GROQ API Key: ").strip()
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is required. Please enter it.")

client = Groq(api_key=GROQ_API_KEY)
LLM_MODEL = "llama-3.1-8b-instant"

# ==============================
# INITIALIZE MODELS
# ==============================
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
text_chunks = []

# ==============================
# EXCEL FILE UPLOAD FOR COLAB
# ==============================
def upload_excel_file():
    """Upload Excel file in Colab"""
    print("📂 Please upload your Excel file (mm3.xlsx or similar)...")
    uploaded = files.upload()

    for filename in uploaded.keys():
        print(f"✅ Uploaded: {filename}")
        return filename

    # If no file uploaded, use sample
    print("⚠️ No file uploaded. Using sample data...")
    return None

# ==============================
# EXCEL DATA EXTRACTION
# ==============================
def extract_text_from_excel(file_path):
    """Extract and combine all text from Excel file"""
    try:
        df = pd.read_excel(file_path)
        text_content = []

        # Extract text from all columns and rows
        for col in df.columns:
            for cell in df[col].dropna().astype(str):
                if cell.strip():
                    text_content.append(cell.strip())

        return "\n".join(text_content)
    except Exception as e:
        print(f"❌ Error reading Excel file: {e}")
        return ""

# ==============================
# CHUNKING
# ==============================
def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
    return chunks

# ==============================
# LOAD & EMBED EXCEL DOCUMENT
# ==============================
def load_documents():
    global text_chunks
    print(" Loading Excel document...")

    # Upload or use mm3.xlsx
    filename = upload_excel_file()

    if filename and os.path.exists(filename):
        file_path = filename
    elif os.path.exists("mm3.xlsx"):
        file_path = "mm3.xlsx"
        print(f"📁 Using existing file: mm3.xlsx")
    else:
        print("❌ No Excel file found. Please upload mm3.xlsx")
        return

    raw_text = extract_text_from_excel(file_path)

    if not raw_text.strip():
        raise ValueError("No text found in Excel file!")

    chunks = chunk_text(raw_text)
    text_chunks.extend(chunks)

    if not text_chunks:
        raise ValueError("No text chunks created from Excel file!")

    embeddings = embedding_model.encode(
        text_chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    faiss_index.add(embeddings)
    print(f" {len(text_chunks)} chunks embedded into FAISS from Excel file")

# ==============================
# RAG PIPELINE
# ==============================
def rag_chat(user_query):
    query_embedding = embedding_model.encode(
        [user_query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    scores, indices = faiss_index.search(query_embedding, TOP_K)
    context = "\n\n".join([text_chunks[i] for i in indices[0]])

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a Medical Advisor named MediQuery. "
                    "Respond in a direct, professional manner as if you are a trained medical professional. "
                    "Do NOT mention phrases like 'according to the context', 'provided policy', or 'document'. "
                    "Only provide the final answer. "
                    "If the information is not available, clearly say that you do not have that information."
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{user_query}"
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content

# ==============================
# DYNAMIC WELCOME MESSAGE
# ==============================
def get_welcome_message():
    return (
        f"👋Hi! I'm MediQuery your Medical Advisor AI. "
        f"I have all the information about your Headaches, Diziness, Pain, "
        f"and other symptoms. How can I assist you today?"
    )

# ==============================
# CHAT FUNCTION (FIXED FOR type='messages')
# ==============================
def chat_ui(message, history):
    if not message.strip():
        return history, ""

    # Add user message
    history.append({"role": "user", "content": message})

    # Get RAG response
    answer = rag_chat(message)

    # Add assistant message
    history.append({"role": "assistant", "content": answer})

    return history, ""

# ==============================
# MAIN UI
# ==============================
if __name__ == "__main__":
    load_documents()  # Load and embed Excel document

    welcome_message = [
        {"role": "assistant", "content": get_welcome_message()}
    ]

    with gr.Blocks(
        title="Medicurey - Medical chatbot ",
        css="""
        /* Global background */
        body { background-color: #2C3E50; }
        .gradio-container { background-color: #2C3E50; }

        /* Chat bubbles */
        #chatbot .message.user {
            background-color: #2C3E50 !important;
            color: white;
            border-radius: 10px;
            border: 1px solid #581845;
        }

        #chatbot .message.bot {
            background-color: #2C3E50 !important;
            color: white;
            border-radius: 10px;
            border: 1px solid #581845;
        }

        /* Input textbox */
        #input-box textarea {
            background-color: #000000 !important;
            color: white !important;
            border: 2px solid #581845 !important;
            border-radius: 8px;
        }

        #input-box textarea::placeholder {
            color: #581845;
        }

        /* SEND BUTTON */
        #send-btn {
            background-color: #581845 !important;
            color: white !important;
            border: 2px solid #581845 !important;
            border-radius: 8px;
            font-weight: 600;
        }

        #send-btn:hover {
            background-color: #581845 !important;
            border-color: #581845 !important;
            color: #FFFFFF !important;
        }
        """
    ) as demo:

        # Header
        gr.Markdown("""
        <div style="background-color:black; padding:20px; border-radius:10px; text-align:center;">
            <h1 style="color:#581845;">MediQuery </h1>
            <p style="color:white; font-size:14px;">
                Ask questions about <b>Headaches, Nausea or any other symptoms.</b>.
                <span style='color:#581845;'> AI-powered</span>
            </p>
        </div>
        """)

        chatbot = gr.Chatbot(
            label="MediQuery Chatbot",
            height=350,
            value=welcome_message,
            elem_id="chatbot",
            type="messages"
        )

        state = gr.State(welcome_message)

        with gr.Row():
            msg = gr.Textbox(
                placeholder="Give your symptoms here...",
                show_label=False,
                scale=8,
                lines=2,
                elem_id="input-box"
            )
            send = gr.Button("Send", scale=2, elem_id="send-btn")

        send.click(chat_ui, inputs=[msg, state], outputs=[chatbot, msg])
        msg.submit(chat_ui, inputs=[msg, state], outputs=[chatbot, msg])

    demo.launch()