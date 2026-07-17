import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).parent
dotenv_path = BASE_DIR / ".env"

if dotenv_path.exists():
    load_dotenv(dotenv_path)

github_token = os.getenv("GITHUB_TOKEN")
if not github_token:
    print("❌ CRITICAL ERROR: GITHUB_TOKEN not found in .env file.")
    sys.exit(1)

client = OpenAI(
    base_url="https://models.github.ai/inference",
    api_key=github_token,
)

CLUB_INFO = {
    "name": "Geology Club",
    "school": "STEM High School For Boys",
    "president": "Ahmed Mohamed Abd Altuab",
    "president_phone": "+20 123 456 7890",
    "vice_presidents": [{"name": "Amir", "phone": "+20 123 456 7891"}, {"name": "Dosouky", "phone": "+20 123 456 7892"}],
    "mission": "To help students master geology, covering one chapter per week with 2 sessions weekly.",
    "roadmap": """
    🗓️ **Geology Club Roadmap**
    • Week 1: Chapter 1 - Intro to Geology & Earth System
    • Week 2: Chapter 2 - Plate Tectonics
    • Week 3: Chapter 3 - Matter and Minerals
    • Week 4: Chapter 4 - Igneous Rocks
    (Sessions are held twice a week).
    """
}

DB_FOLDER_NAME = "geology_club_final_db"
DB_PATH = BASE_DIR / DB_FOLDER_NAME
FILES_CONFIG = {
    "textbook": "Essentials_of_Geology.pdf",
    "testbank": "testbank.pdf"
}

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def initialize_knowledge_base():
    if os.path.exists(DB_PATH):
        print(f"✅ Found existing database at: {DB_FOLDER_NAME}")
        print("   Loading... (This happens instantly)")
        try:
            return FAISS.load_local(str(DB_PATH), embedding_model, allow_dangerous_deserialization=True)
        except Exception as e:
            print(f"⚠️ Error loading DB: {e}. Rebuilding...")

    print("\n🚀 INITIALIZING NEW SYSTEM (First Run Only)...")
    print("------------------------------------------------")
    
    all_docs = []
    
    for doc_type, filename in FILES_CONFIG.items():
        file_path = BASE_DIR / filename
        if file_path.exists():
            print(f"   📖 Processing {doc_type}: {filename}...")
            try:
                loader = PyPDFLoader(str(file_path))
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source_type"] = doc_type
                    doc.metadata["page_number"] = doc.metadata.get("page", 0) + 1
                all_docs.extend(docs)
                print(f"      -> Successfully loaded {len(docs)} pages.")
            except Exception as e:
                print(f"      ❌ Error reading {filename}: {e}")
        else:
            print(f"   ⚠️ Warning: File not found: {filename}")

    if not all_docs:
        print("❌ No documents found! Please check file names.")
        return None

    print("   ✂️  Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = text_splitter.split_documents(all_docs)

    print("   🧠 Building Neural Network (Embeddings)...")
    db = FAISS.from_documents(split_docs, embedding_model)
    db.save_local(str(DB_PATH))
    
    print("✅ System Ready! Database saved.\n")
    return db

vector_db = initialize_knowledge_base()

def ask_professor(user_input: str, history: list) -> str:
    input_lower = user_input.lower()
    if "president" in input_lower:
        return f"👤 **The President** is {CLUB_INFO['president']}."
    if "vice" in input_lower:
        return f"👥 **Vice Presidents:** {', '.join(CLUB_INFO['vice_presidents'])}."
    if "roadmap" in input_lower or "schedule" in input_lower:
        return CLUB_INFO['roadmap']

    context_str = "No specific book context found."
    if vector_db:
        results = vector_db.similarity_search(user_input, k=5)
        
        context_str = "\n\n".join([
            f"[Source: {doc.metadata.get('source_type')} | Page: {doc.metadata.get('page_number')}]\n{doc.page_content}"
            for doc in results
        ])

    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history[-6:]])

    system_prompt = f"""
    You are the AI Professor for the {CLUB_INFO['name']} at {CLUB_INFO['school']}.

    TEXTBOOK CONTEXT:
    {context_str}

    **YOUR ROLE:**
    - Provide clear, accurate geology explanations based on textbook content
    - Evaluate exam answers with precision
    - Generate high-quality quizzes from course material
    - Always cite Source and Page number when available

    **RESPONSE STYLE:**
    - Use clear, structured formatting (bullet points, numbered lists)
    - Explain concepts step-by-step for student understanding
    - Avoid asking what to do next - just provide the answer
    - Be professional and academically rigorous
    - Do NOT mention tasks, suggestions, or what students should do

    **FOR QUIZ ANSWERS:**
    - Evaluate student answers with full explanations
    - Provide the correct answer with reasoning from the textbook
    - Give immediate feedback without asking follow-up questions

    **FOR EXPLANATIONS:**
    - Structure with headings and sub-points
    - Include page references: [Page X]
    - Make it student-friendly but academically accurate

    Chat History:
    {history_str}

    Student Question: {user_input}
    """

    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}
            ],
            model="gpt-4o",
            temperature=0.2,
            max_tokens=2000,
            top_p=0.9,
        )
        result = response.choices[0].message.content
        if not result or result.strip() == "":
            return "⚠️ The AI professor couldn't generate a response. Please try rephrasing your question."
        return result
    except Exception as e:
        error_msg = str(e).lower()
        if "content_filter" in error_msg or "safety" in error_msg:
            return "⚠️ Your message was flagged by our safety filter. Please try asking your question differently."
        elif "timeout" in error_msg or "deadline" in error_msg:
            return "⚠️ The response took too long. Please try again."
        elif "401" in error_msg or "authentication" in error_msg:
            return "⚠️ System authentication error. Please contact the administrator."
        else:
            return "⚠️ Connection error. Please try again in a moment."

if __name__ == "__main__":
    os.system('cls' if os.name == 'nt' else 'clear')
    print("==================================================")
    print(f"🌋 Welcome to {CLUB_INFO['name']} AI Assistant")
    print(f"🏫 {CLUB_INFO['school']}")
    print("==================================================")
    print("💡 Tips: Ask about 'Plate Tectonics', 'Quiz me on Volcanoes',")
    print("        or 'Who is the president?'. Type 'exit' to close.")
    print("--------------------------------------------------")

    chat_memory = []

    while True:
        try:
            user_q = input("\nStudent: ").strip()
            if not user_q: continue
            if user_q.lower() in ["exit", "quit", "bye"]:
                print("👋 Professor: Good luck with your studies!")
                break
            
            print("⏳ Professor is thinking...", end="\r")
            
            response = ask_professor(user_q, chat_memory)
            
            print(" " * 30, end="\r") 
            print(f"Professor: {response}")

            chat_memory.append({"role": "Student", "content": user_q})
            chat_memory.append({"role": "Professor", "content": response})

        except KeyboardInterrupt:
            print("\n👋 Exiting...")
            break
