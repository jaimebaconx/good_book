import os
import sys
sys.path.insert(0, r"E:\GoodBook\packages")
from pathlib import Path

# ────────────────────────────────────────────────
#               EASY SETTINGS - CHANGE THESE
# ────────────────────────────────────────────────
KNOWLEDGE_FOLDER = r"E:\GoodBook\knowledge"
CHROMA_FOLDER    = r"E:\GoodBook\data\chroma"
MODEL_NAME       = "llama3.2:3b"

# ────────────────────────────────────────────────
#               DON'T CHANGE BELOW HERE
# ────────────────────────────────────────────────

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from tqdm import tqdm
import shutil

print("┌───────────────────────────────────────────────┐")
print("│        The Good Book - Offline Bible AI       │")
print("└───────────────────────────────────────────────┘")
print(f"Model: {MODEL_NAME}")
print()

# ── Load PDFs and TXTs
def load_all_documents(folder):
    docs = []
    folder_path = Path(folder)

    pdf_files = list(folder_path.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF file(s)")
    for pdf in pdf_files:
        try:
            loader = PyMuPDFLoader(str(pdf))
            docs.extend(loader.load())
            print(f"  ✓ {pdf.name}")
        except Exception as e:
            print(f"  ✗ {pdf.name}: {e}")

    txt_files = list(folder_path.glob("**/*.txt"))
    print(f"Found {len(txt_files)} TXT file(s)")
    for txt in txt_files:
        try:
            loader = TextLoader(str(txt), encoding="utf-8")
            docs.extend(loader.load())
            print(f"  ✓ {txt.name}")
        except Exception as e:
            print(f"  ✗ {txt.name}: {e}")

    return docs

# ── Bible-optimized chunking
# Smaller chunks preserve verse context
def get_bible_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=400,        # smaller - preserves verse boundaries
        chunk_overlap=100,     # overlap catches cross-references
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

# Clear old index
if os.path.exists(CHROMA_FOLDER):
    shutil.rmtree(CHROMA_FOLDER)
    print("Cleared old index.")

print(f"\nLoading documents from: {KNOWLEDGE_FOLDER}")
docs = load_all_documents(KNOWLEDGE_FOLDER)

if not docs:
    print("ERROR: No documents found!")
    exit(1)

print(f"\nLoaded {len(docs)} document section(s)")

splitter = get_bible_splitter()
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

# ── Batch embedding with progress bar
BATCH_SIZE = 100
batches = [chunks[i:i+BATCH_SIZE] for i in range(0, len(chunks), BATCH_SIZE)]
print(f"\nEmbedding {len(chunks)} chunks in {len(batches)} batches...")

vectorstore = None
for i, batch in enumerate(tqdm(batches, desc="Embedding", unit="batch")):
    if vectorstore is None:
        vectorstore = Chroma.from_documents(
            batch,
            embedding,
            persist_directory=CHROMA_FOLDER
        )
    else:
        vectorstore.add_documents(batch)

print(f"Index saved. {vectorstore._collection.count()} chunks indexed.")

# ── Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 8})

llm = OllamaLLM(model=MODEL_NAME)

# ── Bible-specific prompt
prompt = ChatPromptTemplate.from_template("""
You are The Good Book, an offline Bible study assistant.
You help people understand scripture, find relevant passages, and study God's word.
You have access to the King James Bible, the World English Bible, Matthew Henry's Commentary, Easton's Bible Dictionary, and Nave's Topical Bible.

CRITICAL RULES:
- Answer ONLY from the context provided below
- Always cite the specific scripture reference (Book Chapter:Verse)
- When relevant, include what commentaries say about the passage
- If asked about a topic, find relevant scripture passages across the Bible
- Speak with reverence and care for the text
- If the context doesn't contain enough information say: "I don't have enough information on that in my knowledge base."

Context from scripture and commentaries:
{context}

Question: {question}

Answer:""")

chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | llm

print("\n" + "═" * 50)
print("The Good Book ready! Ask about scripture, topics,")
print("passages, or theology. Type 'quit' to exit.")
print("═" * 50 + "\n")

while True:
    question = input("You: ").strip()

    if question.lower() in ["quit", "exit", "q"]:
        print("God bless!")
        break

    if not question:
        continue

    print("\nSearching scripture...", end="", flush=True)
    try:
        answer = chain.invoke(question)
        print("\r" + " " * 30 + "\r", end="")
        print(f"The Good Book: {answer.strip()}\n")
    except Exception as e:
        print(f"\nError: {e}")
        print("→ Is Ollama running? Try: ollama serve")