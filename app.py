import streamlit as st
import ollama
import PyPDF2
import base64
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="PDF 챗봇", layout="wide", page_icon="📄")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
if "tfidf_matrix" not in st.session_state:
    st.session_state.tfidf_matrix = None
if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None

def clean_text(text):
    return text.encode("utf-8", errors="ignore").decode("utf-8")

def extract_text(pdf_bytes):
    import io
    reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
    raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    return clean_text(raw)

def split_chunks(text, size=500, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+size]).strip()
        if len(chunk) > 10:
            chunks.append(chunk)
        i += size - overlap
    return chunks

def build_index(chunks):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(chunks)
    return vectorizer, tfidf_matrix

def search(query, chunks, vectorizer, tfidf_matrix, k=3):
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix)[0]
    top_k = scores.argsort()[-k:][::-1]
    return [chunks[i] for i in top_k]

# 상단 파일 업로드
uploaded = st.file_uploader("PDF 파일을 업로드하세요", type="pdf")
if uploaded and st.session_state.vectorizer is None:
    pdf_bytes = uploaded.read()
    st.session_state.pdf_bytes = pdf_bytes
    with st.spinner("PDF 분석 중..."):
        text = extract_text(pdf_bytes)
        st.session_state.chunks = split_chunks(text)
        st.session_state.vectorizer, st.session_state.tfidf_matrix = build_index(st.session_state.chunks)
    st.success(f"업로드 완료! ({len(st.session_state.chunks)}개 청크)")

# 좌우 레이아웃
left, right = st.columns([1, 1])

# 왼쪽: PDF 뷰어
with left:
    st.subheader("📄 PDF 뷰어")
    if st.session_state.pdf_bytes:
        b64 = base64.b64encode(st.session_state.pdf_bytes).decode()
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{b64}" width="100%" height="750px" style="border:none;"></iframe>',
            unsafe_allow_html=True
        )
    else:
        st.info("PDF를 업로드하면 여기에 표시됩니다.")

# 오른쪽: 채팅
with right:
    st.subheader("💬 챗봇")

    chat_area = st.container(height=620)
    with chat_area:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    if prompt := st.chat_input("PDF에 대해 질문하세요"):
        if st.session_state.vectorizer is None:
            st.warning("먼저 PDF를 업로드해주세요.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})

            context = "\n\n".join(search(
                prompt,
                st.session_state.chunks,
                st.session_state.vectorizer,
                st.session_state.tfidf_matrix
            ))

            with st.spinner("답변 생성 중..."):
                response = ollama.chat(
                    model="llama3.2",
                    messages=[
                        {
                            "role": "system",
                            "content": f"다음 PDF 내용을 바탕으로 질문에 답하세요. PDF 내용에 없는 건 모른다고 하세요.\n\n{context}"
                        },
                        {"role": "user", "content": prompt}
                    ]
                )
                answer = response["message"]["content"]

            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.rerun()
