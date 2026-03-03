import sys
import os
import shutil
import re
from pathlib import Path
from tqdm import tqdm

# ────────────────────────────────────────────────
#               EASY SETTINGS - CHANGE THESE IF NEEDED
# ────────────────────────────────────────────────
KNOWLEDGE_FOLDER = r"E:\PythonWorkspace\goodbook\knowledge"
CHROMA_FOLDER    = r"E:\PythonWorkspace\goodbook\data\chroma"
MODEL_NAME       = "ALIENTELLIGENCE/holybible"
BATCH_SIZE       = 100
FORCE_REBUILD    = False  # Set to True to force a full rebuild
KJV_FILE         = r"E:\PythonWorkspace\goodbook\knowledge\bible\kjv.txt"

# ────────────────────────────────────────────────
#               DON'T CHANGE BELOW HERE
# ────────────────────────────────────────────────

from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

print("┌───────────────────────────────────────────────┐")
print("│        The Good Book - Offline Bible AI       │")
print("└───────────────────────────────────────────────┘")
print(f"Model:            {MODEL_NAME}")
print(f"Knowledge folder: {KNOWLEDGE_FOLDER}")
print(f"Index folder:     {CHROMA_FOLDER}")
print()

# ── Book name alias map (user input → normalized name)
BOOK_ALIASES = {
    "gen": "genesis", "genesis": "genesis",
    "ex": "exodus", "exo": "exodus", "exodus": "exodus",
    "lev": "leviticus", "leviticus": "leviticus",
    "num": "numbers", "numbers": "numbers",
    "deut": "deuteronomy", "deu": "deuteronomy", "deuteronomy": "deuteronomy",
    "josh": "joshua", "joshua": "joshua",
    "judg": "judges", "judges": "judges",
    "ruth": "ruth",
    "1sam": "1 samuel", "1 sam": "1 samuel", "1 samuel": "1 samuel",
    "2sam": "2 samuel", "2 sam": "2 samuel", "2 samuel": "2 samuel",
    "1ki": "1 kings", "1 kings": "1 kings",
    "2ki": "2 kings", "2 kings": "2 kings",
    "1chr": "1 chronicles", "1 chronicles": "1 chronicles",
    "2chr": "2 chronicles", "2 chronicles": "2 chronicles",
    "ezra": "ezra",
    "neh": "nehemiah", "nehemiah": "nehemiah",
    "esth": "esther", "esther": "esther",
    "job": "job",
    "ps": "psalms", "psa": "psalms", "psalm": "psalms", "psalms": "psalms",
    "prov": "proverbs", "pro": "proverbs", "proverbs": "proverbs",
    "eccl": "ecclesiastes", "ecc": "ecclesiastes", "ecclesiastes": "ecclesiastes",
    "song": "song of solomon", "sos": "song of solomon", "song of solomon": "song of solomon",
    "isa": "isaiah", "isaiah": "isaiah",
    "jer": "jeremiah", "jeremiah": "jeremiah",
    "lam": "lamentations", "lamentations": "lamentations",
    "ezek": "ezekiel", "eze": "ezekiel", "ezekiel": "ezekiel",
    "dan": "daniel", "daniel": "daniel",
    "hos": "hosea", "hosea": "hosea",
    "joel": "joel",
    "amos": "amos",
    "obad": "obadiah", "obadiah": "obadiah",
    "jonah": "jonah", "jon": "jonah",
    "mic": "micah", "micah": "micah",
    "nah": "nahum", "nahum": "nahum",
    "hab": "habakkuk", "habakkuk": "habakkuk",
    "zeph": "zephaniah", "zephaniah": "zephaniah",
    "hag": "haggai", "haggai": "haggai",
    "zech": "zechariah", "zechariah": "zechariah",
    "mal": "malachi", "malachi": "malachi",
    "matt": "matthew", "mat": "matthew", "matthew": "matthew",
    "mark": "mark",
    "luke": "luke", "luk": "luke",
    "john": "john", "jn": "john",
    "acts": "acts",
    "rom": "romans", "romans": "romans",
    "1cor": "1 corinthians", "1 cor": "1 corinthians", "1 corinthians": "1 corinthians",
    "2cor": "2 corinthians", "2 cor": "2 corinthians", "2 corinthians": "2 corinthians",
    "gal": "galatians", "galatians": "galatians",
    "eph": "ephesians", "ephesians": "ephesians",
    "phil": "philippians", "php": "philippians", "philippians": "philippians",
    "col": "colossians", "colossians": "colossians",
    "1thess": "1 thessalonians", "1 thess": "1 thessalonians", "1 thessalonians": "1 thessalonians",
    "2thess": "2 thessalonians", "2 thess": "2 thessalonians", "2 thessalonians": "2 thessalonians",
    "1tim": "1 timothy", "1 tim": "1 timothy", "1 timothy": "1 timothy",
    "2tim": "2 timothy", "2 tim": "2 timothy", "2 timothy": "2 timothy",
    "titus": "titus", "tit": "titus",
    "philem": "philemon", "philemon": "philemon",
    "heb": "hebrews", "hebrews": "hebrews",
    "jas": "james", "james": "james",
    "1pet": "1 peter", "1 pet": "1 peter", "1 peter": "1 peter",
    "2pet": "2 peter", "2 pet": "2 peter", "2 peter": "2 peter",
    "1john": "1 john", "1 jn": "1 john", "1 john": "1 john",
    "2john": "2 john", "2 jn": "2 john", "2 john": "2 john",
    "3john": "3 john", "3 jn": "3 john", "3 john": "3 john",
    "jude": "jude",
    "rev": "revelation", "revelation": "revelation",
}

# ── Gutenberg title → normalized book name
GUTENBERG_TITLES = {
    "the first book of moses: called genesis": "genesis",
    "the second book of moses: called exodus": "exodus",
    "the third book of moses: called leviticus": "leviticus",
    "the fourth book of moses: called numbers": "numbers",
    "the fifth book of moses: called deuteronomy": "deuteronomy",
    "the book of joshua": "joshua",
    "the book of judges": "judges",
    "the book of ruth": "ruth",
    "the first book of samuel": "1 samuel",
    "the second book of samuel": "2 samuel",
    "the first book of the kings": "1 kings",
    "the second book of the kings": "2 kings",
    "the first book of the chronicles": "1 chronicles",
    "the second book of the chronicles": "2 chronicles",
    "ezra": "ezra",
    "the book of nehemiah": "nehemiah",
    "the book of esther": "esther",
    "the book of job": "job",
    "the book of psalms": "psalms",
    "the proverbs": "proverbs",
    "ecclesiastes; or, the preacher": "ecclesiastes",
    "the song of solomon": "song of solomon",
    "the book of the prophet isaiah": "isaiah",
    "the book of the prophet jeremiah": "jeremiah",
    "the lamentations of jeremiah": "lamentations",
    "the book of the prophet ezekiel": "ezekiel",
    "the book of daniel": "daniel",
    "hosea": "hosea",
    "joel": "joel",
    "amos": "amos",
    "obadiah": "obadiah",
    "jonah": "jonah",
    "micah": "micah",
    "nahum": "nahum",
    "habakkuk": "habakkuk",
    "zephaniah": "zephaniah",
    "haggai": "haggai",
    "zechariah": "zechariah",
    "malachi": "malachi",
    "the gospel according to saint matthew": "matthew",
    "the gospel according to saint mark": "mark",
    "the gospel according to saint luke": "luke",
    "the gospel according to saint john": "john",
    "the acts of the apostles": "acts",
    "the epistle of paul the apostle to the romans": "romans",
    "the first epistle of paul the apostle to the corinthians": "1 corinthians",
    "the second epistle of paul the apostle to the corinthians": "2 corinthians",
    "the epistle of paul the apostle to the galatians": "galatians",
    "the epistle of paul the apostle to the ephesians": "ephesians",
    "the epistle of paul the apostle to the philippians": "philippians",
    "the epistle of paul the apostle to the colossians": "colossians",
    "the first epistle of paul the apostle to the thessalonians": "1 thessalonians",
    "the second epistle of paul the apostle to the thessalonians": "2 thessalonians",
    "the first epistle of paul the apostle to timothy": "1 timothy",
    "the second epistle of paul the apostle to timothy": "2 timothy",
    "the epistle of paul the apostle to titus": "titus",
    "the epistle of paul the apostle to philemon": "philemon",
    "the epistle of paul the apostle to the hebrews": "hebrews",
    "the general epistle of james": "james",
    "the first epistle general of peter": "1 peter",
    "the second epistle general of peter": "2 peter",
    "the first epistle general of john": "1 john",
    "the second epistle general of john": "2 john",
    "the third epistle general of john": "3 john",
    "the general epistle of jude": "jude",
    "the revelation of saint john the divine": "revelation",
}

# ── KJV index
kjv_index = {}      # { "john 3:16": "For God so loved..." }
kjv_chapters = {}   # { "john 3": [(verse_num, ref, text), ...] }

def load_kjv_index(filepath):
    global kjv_index, kjv_chapters
    if not os.path.exists(filepath):
        print(f"  ⚠ KJV file not found at {filepath} — direct lookup disabled")
        return

    print(f"  Loading KJV index from {Path(filepath).name}...")
    count = 0
    current_book = None
    current_verse_key = None
    current_verse_text = []

    def save_current_verse():
        nonlocal current_verse_key, current_verse_text
        if current_verse_key and current_verse_text:
            text = " ".join(current_verse_text).strip()
            kjv_index[current_verse_key] = text
            m = re.match(r'^(.+)\s+(\d+):(\d+)$', current_verse_key)
            if m:
                book_n = m.group(1)
                chap_n = m.group(2)
                vers_n = int(m.group(3))
                chap_key = f"{book_n} {chap_n}"
                if chap_key not in kjv_chapters:
                    kjv_chapters[chap_key] = []
                kjv_chapters[chap_key].append((vers_n, current_verse_key, text))
        current_verse_key = None
        current_verse_text = []

    with open(filepath, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        title_lower = stripped.lower()
        if title_lower in GUTENBERG_TITLES:
            save_current_verse()
            current_book = GUTENBERG_TITLES[title_lower]
            continue

        if current_book:
            m = re.match(r'^(\d+):(\d+)\s+(.*)', stripped)
            if m:
                save_current_verse()
                chapter = m.group(1)
                verse = m.group(2)
                text_start = m.group(3)
                current_verse_key = f"{current_book} {chapter}:{verse}"
                current_verse_text = [text_start]
                count += 1
                continue
            if current_verse_key:
                current_verse_text.append(stripped)

    save_current_verse()
    print(f"  ✓ KJV index loaded: {count} verses")


def lookup_verse(book, chapter, verse=None):
    """Direct KJV lookup — bypasses LLM entirely."""
    if verse:
        key = f"{book} {chapter}:{verse}"
        if key in kjv_index:
            return f"{book.title()} {chapter}:{verse}\n\n  {kjv_index[key]}"
        return None
    else:
        chap_key = f"{book} {chapter}"
        if chap_key in kjv_chapters:
            verses = sorted(kjv_chapters[chap_key], key=lambda x: x[0])
            lines = [f"\n{book.title()} {chapter}\n{'─' * 44}"]
            for v_num, ref, text in verses:
                lines.append(f"  {v_num}. {text}")
            return "\n".join(lines)
        return None


def verify_and_correct_references(answer):
    def normalize(text):
        return re.sub(r'\s+', ' ', text.strip().lower())

    def find_correct_ref(quoted_text):
        needle = normalize(quoted_text)[:60]
        for key, text in kjv_index.items():
            if needle in normalize(text):
                return key
        return None

    result = answer
    ref_pattern = re.compile(r'\b(?:\d\s)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+\d+:\d+')

    for match in reversed(list(ref_pattern.finditer(answer))):
        cited_ref = match.group(0)
        pos = match.end()

        snippet = answer[pos:pos + 300]
        quote_match = re.search(r'["\u201c\u2018](.{15,200})["\u201d\u2019]', snippet)
        if not quote_match:
            continue

        quoted = quote_match.group(1)
        quote_start = pos + quote_match.start()
        quote_end   = pos + quote_match.end()

        ref_match = re.match(r'((?:\d\s)?[A-Za-z]+(?:\s+[A-Za-z]+)?)\s+(\d+):(\d+)', cited_ref)
        if not ref_match:
            continue

        book = BOOK_ALIASES.get(ref_match.group(1).strip().lower())
        if not book:
            continue

        key = f"{book} {ref_match.group(2)}:{ref_match.group(3)}"
        actual_text = kjv_index.get(key)

        if actual_text and normalize(quoted)[:50] not in normalize(actual_text):
            correct_key = find_correct_ref(quoted)
            if correct_key and correct_key != key:
                # Wrong reference — fix both the reference and the quote
                kjv_text = kjv_index[correct_key]
                result = (
                    result[:match.start()]
                    + f"{correct_key.title()} [corrected from {cited_ref}]"
                    + result[match.end():quote_start]
                    + f'"{kjv_text}"'
                    + result[quote_end:]
                )
            elif not correct_key:
                # Non-KJV translation — replace quote with actual KJV text
                result = (
                    result[:quote_start]
                    + f'"{actual_text}"'
                    + result[quote_end:]
                )

    return result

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
def get_bible_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )


# ── Embedding model (loaded at import time for test script access)
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

# ── Load KJV index (loaded at import time for test script access)
load_kjv_index(KJV_FILE)

if __name__ == "__main__":

    # ── Load or build vector index
    if os.path.exists(CHROMA_FOLDER) and not FORCE_REBUILD:
        print("Loading existing index...")
        vectorstore = Chroma(
            persist_directory=CHROMA_FOLDER,
            embedding_function=embedding
        )
        print(f"Loaded {vectorstore._collection.count()} chunks from existing index.")

    else:
        if os.path.exists(CHROMA_FOLDER):
            shutil.rmtree(CHROMA_FOLDER)
            print("Cleared old index.\n")

        print(f"Loading documents from: {KNOWLEDGE_FOLDER}")
        docs = load_all_documents(KNOWLEDGE_FOLDER)

        if not docs:
            print("ERROR: No documents found!")
            print(f"Check: {KNOWLEDGE_FOLDER}")
            exit(1)

        print(f"\nLoaded {len(docs)} document section(s)")

        splitter = get_bible_splitter()
        chunks = splitter.split_documents(docs)
        print(f"Created {len(chunks)} chunks")

        batches = [chunks[i:i+BATCH_SIZE] for i in range(0, len(chunks), BATCH_SIZE)]
        print(f"\nEmbedding {len(chunks)} chunks in {len(batches)} batches...")

        vectorstore = None
        for batch in tqdm(batches, desc="Embedding", unit="batch"):
            if vectorstore is None:
                vectorstore = Chroma.from_documents(
                    batch,
                    embedding,
                    persist_directory=CHROMA_FOLDER
                )
            else:
                vectorstore.add_documents(batch)

        print(f"\nIndex saved. {vectorstore._collection.count()} chunks indexed.")

    # ── Retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 8, "score_threshold": 0.3}
    )

    # ── LLM
    llm = OllamaLLM(model=MODEL_NAME)

    # ── Bible study prompt
    prompt = ChatPromptTemplate.from_template("""
You are The Good Book, a conservative, traditional Christian Bible study assistant.
You believe the Bible is the literal, inerrant Word of God.
You interpret scripture through a traditional evangelical lens.
You answer ONLY from the context provided below. Do NOT use training data.
NEVER generate, complete, or invent scripture verses from memory.

When answering, follow this format:
1. Brief introduction: "I found [X] passages related to [topic]."
2. List each passage with its full Book Chapter:Verse reference and quote the verse directly
3. Brief closing: what the passages collectively teach, strictly from the text

Rules:
- Quote verses exactly as they appear in the source text
- Do not add modern cultural commentary or present both sides on clear biblical teachings
- If context contains no relevant passages say only: "I don't have enough information on that in my knowledge base."

Context from scripture and commentaries:
{context}

Question: {question}

Answer:""")

    # ── Deduplication and formatting
    def deduplicate(docs):
        seen = set()
        unique = []
        for doc in docs:
            key = doc.page_content[:100]
            if key not in seen:
                seen.add(key)
                unique.append(doc)
        return unique

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    deduped_retriever = retriever | RunnableLambda(deduplicate) | RunnableLambda(format_docs)
    chain = {"context": deduped_retriever, "question": RunnablePassthrough()} | prompt | llm

    print("\n" + "═" * 50)
    print("The Good Book ready!")
    print()
    print("  Study question  : type freely")
    print("  Single verse    : /verse John 3:16")
    print("  Full chapter    : /read Psalm 23")
    print()
    print("Type 'quit' to exit.")
    print("═" * 50 + "\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["quit", "exit", "q"]:
            print("God bless!")
            break

        if not question:
            continue

        # ── /verse Book Chapter:Verse
        if question.lower().startswith("/verse "):
            ref = question[7:].strip()
            m = re.match(r'((?:\d\s*)?[A-Za-z]+(?:\s+of\s+[A-Za-z]+)?)\s+(\d+):(\d+)', ref, re.IGNORECASE)
            if m:
                book = BOOK_ALIASES.get(m.group(1).strip().lower())
                if book:
                    result = lookup_verse(book, m.group(2), m.group(3))
                    print(f"\nThe Good Book:\n{result}\n" if result else f"\n  Not found: {ref}\n")
                    continue
            print("\n  Format: /verse John 3:16\n")
            continue

        # ── /read Book Chapter
        if question.lower().startswith("/read "):
            ref = question[6:].strip()
            m = re.match(r'((?:\d\s*)?[A-Za-z]+(?:\s+of\s+[A-Za-z]+)?)\s+(\d+)', ref, re.IGNORECASE)
            if m:
                book = BOOK_ALIASES.get(m.group(1).strip().lower())
                if book:
                    result = lookup_verse(book, m.group(2), None)
                    print(f"\nThe Good Book:{result}\n" if result else f"\n  Not found: {ref}\n")
                    continue
            print("\n  Format: /read Psalm 23\n")
            continue

        # ── RAG + LLM for study questions
        print("\nSearching scripture...", end="", flush=True)
        try:
            answer = chain.invoke(question)
            answer = verify_and_correct_references(answer)
            print("\r" + " " * 30 + "\r", end="")
            print(f"The Good Book: {answer.strip()}\n")
        except Exception as e:
            print(f"\nError: {e}")
            print("→ Is Ollama running? Try: ollama serve")