import sys
import os
import hashlib
import pickle
import fitz
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

CACHE_DIR = "/home/ilminkwon/Desktop/pdf-chatbot/.cache"
os.makedirs(CACHE_DIR, exist_ok=True)

load_dotenv(dotenv_path="/home/ilminkwon/Desktop/pdf-chatbot/.env")
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embedder = None  # 백그라운드에서 로딩
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QScrollArea, QLabel, QPushButton, QTextEdit, QLineEdit,
    QFileDialog, QFrame, QSizePolicy
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize, QBuffer, QIODevice
from PyQt6.QtGui import QPixmap, QImage, QIcon
import base64
import io
from PIL import Image


class ModelLoader(QThread):
    model_ready = pyqtSignal()

    def run(self):
        global embedder
        embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.model_ready.emit()


class OllamaThread(QThread):
    response_ready = pyqtSignal(str)

    def __init__(self, question, context):
        super().__init__()
        self.question = question
        self.context = context

    def run(self):
        try:
            response = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {
                        "role": "system",
                        "content": f"다음은 PDF에서 발췌한 내용입니다. 이 내용을 최대한 활용해서 질문에 답하세요. 한국어로 질문하면 한국어로, 영어로 질문하면 영어로 답하세요.\n\n{self.context}"
                    },
                    {"role": "user", "content": self.question}
                ]
            )
            self.response_ready.emit(response.choices[0].message.content)
        except Exception as e:
            self.response_ready.emit(f"오류 발생: {str(e)}")


class ChatPopup(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(360, 500)
        self.setStyleSheet("""
            QFrame {
                background-color: #1e1e2e;
                border-radius: 16px;
                border: 1px solid #444;
            }
        """)
        self.chunks = []
        self.vectorizer = None
        self.tfidf_matrix = None
        self.ollama_thread = None
        self._build_ui()
        self.hide()

    def _load_bot_avatar(self):
        icon_path = "/home/ilminkwon/Desktop/chatbot-chat-message-vectorart_78370-4104.avif"
        pixmap = QPixmap(icon_path).scaled(28, 28, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        if pixmap.isNull():
            return None
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        pixmap.save(buffer, "PNG")
        b64 = base64.b64encode(buffer.data()).decode()
        return f"data:image/png;base64,{b64}"

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.bot_avatar = self._load_bot_avatar()

        # 헤더
        header = QLabel("📄 PDF 챗봇")
        header.setStyleSheet("color: white; font-size: 15px; font-weight: bold;")
        layout.addWidget(header)

        # 대화창
        self.chat_area = QTextEdit()
        self.chat_area.setReadOnly(True)
        self.chat_area.setAcceptRichText(True)
        self.chat_area.setStyleSheet("""
            QTextEdit {
                background-color: #2a2a3e;
                color: #e0e0e0;
                border: none;
                border-radius: 8px;
                font-size: 13px;
                padding: 8px;
            }
        """)
        layout.addWidget(self.chat_area)

        # 입력창 + 전송 버튼
        input_row = QHBoxLayout()
        self.input_box = QLineEdit()
        self.input_box.setPlaceholderText("질문을 입력하세요...")
        self.input_box.setStyleSheet("""
            QLineEdit {
                background-color: #2a2a3e;
                color: white;
                border: 1px solid #555;
                border-radius: 8px;
                padding: 8px;
                font-size: 13px;
            }
        """)
        self.input_box.returnPressed.connect(self.send_message)

        send_btn = QPushButton("전송")
        send_btn.setFixedWidth(56)
        send_btn.setStyleSheet("""
            QPushButton {
                background-color: #7c5cbf;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 8px;
                font-size: 13px;
            }
            QPushButton:hover { background-color: #9370db; }
        """)
        send_btn.clicked.connect(self.send_message)

        input_row.addWidget(self.input_box)
        input_row.addWidget(send_btn)
        layout.addLayout(input_row)

    def set_pdf_data(self, chunks, index):
        self.chunks = chunks
        self.faiss_index = index

    def send_message(self):
        question = self.input_box.text().strip()
        if not question:
            return
        if not self.chunks:
            self.chat_area.append("⚠️ PDF를 먼저 열어주세요.\n")
            return

        self.chat_area.append(f"🙋 나: {question}\n")
        self.input_box.clear()
        self.input_box.setEnabled(False)
        self.chat_area.append("⏳ 답변 생성 중...\n")

        query_vec = embedder.encode([question]).astype("float32")
        _, indices = self.faiss_index.search(query_vec, k=4)
        context = "\n\n".join([self.chunks[i] for i in indices[0] if i < len(self.chunks)])

        self.ollama_thread = OllamaThread(question, context)
        self.ollama_thread.response_ready.connect(self.on_response)
        self.ollama_thread.start()

    def on_response(self, answer):
        cursor = self.chat_area.textCursor()
        content = self.chat_area.toPlainText()
        lines = content.split("\n")
        new_lines = [l for l in lines if "⏳ 답변 생성 중..." not in l]
        self.chat_area.setPlainText("\n".join(new_lines))
        self.chat_area.append(f"🤖 챗봇: {answer}\n")
        self.input_box.setEnabled(True)
        self.input_box.setFocus()


class PDFViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PDF 챗봇 뷰어")
        self.setMinimumSize(1200, 800)
        self.pdf_doc = None
        self.current_page = 0
        self.chunks = []
        self._build_ui()

        self.model_loader = ModelLoader()
        self.model_loader.model_ready.connect(self._on_model_ready)
        self.model_loader.start()
        self.open_btn.setEnabled(False)
        self.open_btn.setText("⏳ 모델 로딩 중...")

    def _on_model_ready(self):
        self.open_btn.setEnabled(True)
        self.open_btn.setText("📂 PDF 열기")

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 왼쪽: PDF 뷰어
        left = QWidget()
        left.setStyleSheet("background-color: #3a3a3a;")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # 상단 툴바
        toolbar = QWidget()
        toolbar.setStyleSheet("background-color: #2b2b2b;")
        toolbar.setFixedHeight(48)
        toolbar_layout = QHBoxLayout(toolbar)

        open_btn = QPushButton("📂 PDF 열기")
        self.open_btn = open_btn
        open_btn.setStyleSheet("""
            QPushButton {
                background-color: #7c5cbf;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 6px 16px;
                font-size: 13px;
            }
            QPushButton:hover { background-color: #9370db; }
        """)
        open_btn.clicked.connect(self.open_pdf)

        self.page_label = QLabel("페이지: - / -")
        self.page_label.setStyleSheet("color: #aaa; font-size: 13px;")

        prev_btn = QPushButton("◀")
        next_btn = QPushButton("▶")
        for btn in [prev_btn, next_btn]:
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #444;
                    color: white;
                    border: none;
                    border-radius: 6px;
                    padding: 6px 12px;
                    font-size: 13px;
                }
                QPushButton:hover { background-color: #666; }
            """)
        prev_btn.clicked.connect(self.prev_page)
        next_btn.clicked.connect(self.next_page)

        toolbar_layout.addWidget(open_btn)
        toolbar_layout.addStretch()
        toolbar_layout.addWidget(prev_btn)
        toolbar_layout.addWidget(self.page_label)
        toolbar_layout.addWidget(next_btn)
        toolbar_layout.addStretch()

        # PDF 페이지 표시 영역
        scroll = QScrollArea()
        scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll.setStyleSheet("border: none;")
        self.page_label_img = QLabel()
        self.page_label_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.page_label_img.setText("PDF 파일을 열어주세요")
        self.page_label_img.setStyleSheet("color: #888; font-size: 16px;")
        scroll.setWidget(self.page_label_img)
        scroll.setWidgetResizable(True)

        left_layout.addWidget(toolbar)
        left_layout.addWidget(scroll)
        main_layout.addWidget(left, stretch=1)

        # 오른쪽: 챗봇 아이콘 영역
        right = QWidget()
        right.setFixedWidth(80)
        right.setStyleSheet("background-color: #2b2b2b;")
        right_layout = QVBoxLayout(right)
        right_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        right_layout.setContentsMargins(8, 20, 8, 8)

        # 챗봇 아이콘 버튼
        self.chat_btn = QPushButton()
        self.chat_btn.setFixedSize(56, 56)
        self.chat_btn.setToolTip("챗봇 열기")
        self.chat_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                border-radius: 28px;
            }
            QPushButton:hover {
                background-color: #3a3a4a;
            }
        """)

        # avif 이미지 로드 (Pillow로 PNG 변환 후 적용)
        icon_path = "/home/ilminkwon/Desktop/chatbot-chat-message-vectorart_78370-4104.avif"
        try:
            pil_img = Image.open(icon_path).convert("RGBA")
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            buf.seek(0)
            qimg = QImage.fromData(buf.read())
            pixmap = QPixmap.fromImage(qimg).scaled(48, 48, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.chat_btn.setIcon(QIcon(pixmap))
            self.chat_btn.setIconSize(QSize(48, 48))
        except Exception:
            self.chat_btn.setText("💬")
            self.chat_btn.setStyleSheet(self.chat_btn.styleSheet() + "font-size: 24px;")

        self.chat_btn.clicked.connect(self.toggle_chat)
        right_layout.addWidget(self.chat_btn)
        main_layout.addWidget(right)

        # 채팅 팝업 (중앙 위젯 위에 띄움)
        self.chat_popup = ChatPopup(central)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reposition_popup()

    def _reposition_popup(self):
        w = self.centralWidget().width()
        h = self.centralWidget().height()
        pw = self.chat_popup.width()
        ph = self.chat_popup.height()
        self.chat_popup.move(w - pw - 88, h - ph - 20)

    def toggle_chat(self):
        if self.chat_popup.isVisible():
            self.chat_popup.hide()
        else:
            self._reposition_popup()
            self.chat_popup.show()
            self.chat_popup.raise_()

    def open_pdf(self):
        path, _ = QFileDialog.getOpenFileName(self, "PDF 열기", "", "PDF Files (*.pdf)")
        if not path:
            return
        self.open_pdf_path(path)

    def open_pdf_path(self, path):
        self.pdf_doc = fitz.open(path)
        self.current_page = 0
        self.render_page()
        self._process_pdf(path)

    def render_page(self):
        if not self.pdf_doc:
            return
        page = self.pdf_doc[self.current_page]
        mat = fitz.Matrix(1.8, 1.8)
        pix = page.get_pixmap(matrix=mat)
        img = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888)
        self.page_label_img.setPixmap(QPixmap.fromImage(img))
        total = len(self.pdf_doc)
        self.page_label.setText(f"페이지: {self.current_page + 1} / {total}")

    def prev_page(self):
        if self.pdf_doc and self.current_page > 0:
            self.current_page -= 1
            self.render_page()

    def next_page(self):
        if self.pdf_doc and self.current_page < len(self.pdf_doc) - 1:
            self.current_page += 1
            self.render_page()

    def _get_cache_key(self, path):
        stat = os.stat(path)
        key = f"{path}_{stat.st_size}_{stat.st_mtime}"
        return hashlib.md5(key.encode()).hexdigest()

    def _process_pdf(self, path):
        cache_key = self._get_cache_key(path)
        cache_file = os.path.join(CACHE_DIR, cache_key + ".pkl")

        if os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                data = pickle.load(f)
            chunks = data["chunks"]
            embeddings = data["embeddings"]
        else:
            text = ""
            for page in self.pdf_doc:
                text += page.get_text() or ""
            text = text.encode("utf-8", errors="ignore").decode("utf-8")

            words = text.split()
            chunks = []
            i = 0
            while i < len(words):
                chunk = " ".join(words[i:i+250]).strip()
                if len(chunk) > 10:
                    chunks.append(chunk)
                i += 200

            embeddings = embedder.encode([str(c) for c in chunks], show_progress_bar=False).astype("float32")
            with open(cache_file, "wb") as f:
                pickle.dump({"chunks": chunks, "embeddings": embeddings}, f)

        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        self.chunks = chunks
        self.chat_popup.set_pdf_data(chunks, index)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = PDFViewer()
    window.show()
    if len(sys.argv) > 1:
        window.open_pdf_path(sys.argv[1])
    sys.exit(app.exec())
