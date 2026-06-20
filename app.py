import os
import streamlit as st
from typing import TypedDict, Literal
from dotenv import load_dotenv

# Import library wajib
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# =====================================================================
# 1. KONFIGURASI ENVIRONMENT & LANGSMITH
# =====================================================================
load_dotenv()

# Pengecekan API Key agar tidak error
if not os.getenv("GROQ_API_KEY") or not os.getenv("LANGCHAIN_API_KEY"):
    st.error("⚠️ API Key Groq atau LangChain belum dikonfigurasi di file .env!")
    st.stop()

# =====================================================================
# 2. ENGINE NLP/LLM (GROQ) & LOGIKA LANGGRAPH
# =====================================================================
# Menggunakan Llama 3.1 via Groq
llm = ChatGroq(
    model="llama-3.1-8b-instant", 
    temperature=0.2,
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# Definisi State untuk menyimpan data percakapan
class SiakadState(TypedDict):
    user_input: str
    chat_history: list
    bot_response: str
    intent: str 

# --- NODE 1: Router (Mendeteksi apakah tanya Skripsi UIR atau Umum) ---
def router_node(state: SiakadState):
    prompt = ChatPromptTemplate.from_template(
        "Analisis pertanyaan mahasiswa Universitas Islam Riau (UIR) berikut. "
        "Jika pertanyaan berkaitan dengan syarat skripsi, judul skripsi, atau pengajuan tugas akhir di UIR, "
        "jawab dengan satu kata: 'skripsi'. Jika hal lain (KRS, SIKAD, UKT, jadwal kuliah), jawab: 'umum'.\n\n"
        "Pertanyaan: {query}\nJawaban:"
    )
    chain = prompt | llm
    result = chain.invoke({"query": state["user_input"]})
    intent_detected = result.content.strip().lower()
    return {"intent": intent_detected}

# --- NODE 2A: Jawaban Akademik Umum UIR (KRS & SIKAD) ---
def general_academic_node(state: SiakadState):
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "Kamu adalah 'Siakad AI', asisten akademik cerdas dari Universitas Islam Riau (UIR). "
            "Berikan informasi yang akurat seputar portal SIKAD UIR (sikad.uir.ac.id). "
            "Jelaskan aturan KRS bahwa beban SKS mahasiswa ditentukan oleh IPK semester sebelumnya: "
            "- IPK > 3.00: Maksimal 24 SKS. "
            "- IPK 2.50 - 2.99: Maksimal 21 SKS. "
            "- IPK < 2.00: Maksimal 15 SKS. "
            "Gunakan gaya bahasa yang sopan, islami, dan profesional sesuai budaya kampus UIR."
        )),
        ("placeholder", "{messages}"),
        ("user", "{user_input}")
    ])
    
    formatted_messages = [(msg["role"], msg["content"]) for msg in state["chat_history"]]
    chain = prompt | llm
    result = chain.invoke({"messages": formatted_messages, "user_input": state["user_input"]})
    return {"bot_response": result.content}

# --- NODE 2B: Pengecekan Syarat Skripsi UIR ---
def skripsi_checker_node(state: SiakadState):
    prompt = ChatPromptTemplate.from_template(
        "Kamu adalah konselor tugas akhir di UIR. Informasikan syarat pengajuan Skripsi di UIR secara umum: "
        "1. Telah menempuh minimal 120-130 SKS (tergantung prodi di UIR).\n"
        "2. IPK minimal 2.00.\n"
        "3. Tidak ada nilai E, dan nilai D tidak boleh lebih dari 10% dari total SKS.\n"
        "4. Lulus mata kuliah Metodologi Penelitian.\n\n"
        "Berikan jawaban yang memotivasi mahasiswa UIR agar cepat lulus dan arahkan untuk konsultasi ke dosen pembimbing."
        "\n\nPertanyaan Mahasiswa: {query}"
    )
    chain = prompt | llm
    result = chain.invoke({"query": state["user_input"]})
    return {"bot_response": result.content}

# --- LOGIKA PENENTU JALUR ---
def route_decision(state: SiakadState) -> Literal["to_skripsi", "to_general"]:
    if "skripsi" in state["intent"]:
        return "to_skripsi"
    return "to_general"

# --- MENYUSUN STRUKTUR LANGGRAPH ---
workflow = StateGraph(SiakadState)

workflow.add_node("router", router_node)
workflow.add_node("general_academic", general_academic_node)
workflow.add_node("skripsi_checker", skripsi_checker_node)

workflow.set_entry_point("router")

workflow.add_conditional_edges(
    "router",
    route_decision,
    {
        "to_skripsi": "skripsi_checker",
        "to_general": "general_academic"
    }
)

workflow.add_edge("skripsi_checker", END)
workflow.add_edge("general_academic", END)

# Compile Agent
siakad_bot = workflow.compile()

# =====================================================================
# 3. ANTARMUKA WEBSITE (STREAMLIT)
# =====================================================================
st.set_page_config(page_title="Siakad AI - UIR Academic Assistant", page_icon="🎓")

# Header dengan identitas UIR
st.title("🎓 Siakad AI: Asisten Akademik UIR")
st.markdown("Selamat datang di layanan bantuan akademik **Universitas Islam Riau**. Tanyakan seputar SIKAD, KRS, atau syarat Skripsi.")
st.write("---")

# Histori Chat
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input Mahasiswa
if user_query := st.chat_input("Tanya Siakad AI... (Contoh: Apa syarat ambil skripsi di UIR?)"):
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Jalankan LangGraph
    with st.spinner("Siakad AI sedang memproses data akademik..."):
        inputs = {
            "user_input": user_query,
            "chat_history": st.session_state.messages[:-1]
        }
        # Eksekusi (LangSmith akan memantau di background)
        result_state = siakad_bot.invoke(inputs)
        response_text = result_state["bot_response"]

    with st.chat_message("assistant"):
        st.markdown(response_text)
    st.session_state.messages.append({"role": "assistant", "content": response_text})