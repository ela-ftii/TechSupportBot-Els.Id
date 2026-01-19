import streamlit as st
import json
from groq import Groq
from rag.pdf_loader import load_pdf_text
from rag.vectorstore import build_index, search

# ================= CONFIG =================
st.set_page_config(
    page_title="ELS.ID Assistant",
    page_icon="🤖",
    layout="centered"
)

# ================= LOAD JSON =================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

lokasi = load_json("data/lokasi.json")
stok = load_json("data/stok.json")
total_care = load_json("data/els_total_care.json")
snk = load_json("data/snk_garansi.json")

# ================= LOAD PDF (RAG) =================
pdf_texts = load_pdf_text("els-02-januari-2026.pdf")
pdf_embeddings = build_index(pdf_texts)

def rag_pdf(query, max_chars=1200):
    docs = search(query, pdf_texts, pdf_embeddings, k=3)
    text = "\n".join(docs)
    return text[:max_chars]

# ================= GROQ =================
client = Groq(api_key=st.secrets["GROQ_API_KEY"])

SYSTEM_PROMPT = f"""
Kamu adalah ELS.ID Assistant (Customer Service Virtual).

Gunakan DATA PRICELIST PDF sebagai SATU-SATUNYA sumber harga.

DATA LOKASI:
{json.dumps(lokasi, ensure_ascii=False)}

DATA ELS TOTAL CARE:
{json.dumps(total_care, ensure_ascii=False)}

SYARAT & KETENTUAN GARANSI:
{json.dumps(snk, ensure_ascii=False)}

ATURAN WAJIB:
- Jangan mengarang harga
- Jika harga tidak ditemukan, arahkan ke CS
- Jawab Bahasa Indonesia, ramah & profesional
"""

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

# ================= UI =================
st.markdown("## 🤖 ELS.ID Assistant")
st.caption("Tanya lokasi, garansi, harga, stok, atau ELS Total Care")

for msg in st.session_state.messages[1:]:
    st.chat_message(msg["role"]).write(msg["content"])

user_input = st.chat_input("Tulis pertanyaan kamu...")

if user_input:
    pdf_context = rag_pdf(user_input)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "system",
            "content": f"DATA PRICELIST PDF (potongan relevan):\n{pdf_context}"
        },
        {"role": "user", "content": user_input}
    ]

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.2
    )

    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.messages.append({
        "role": "assistant",
        "content": response.choices[0].message.content
    })

    st.rerun()
