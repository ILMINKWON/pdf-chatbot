# PDF 챗봇 뷰어 프로젝트

## 프로젝트 개요
PDF 파일을 열면 오른쪽에 챗봇 아이콘이 뜨고, 클릭하면 해당 PDF 내용 기반으로 질문할 수 있는 데스크탑 앱.

## 기술 스택
- PyQt6: 데스크탑 GUI
- PyMuPDF (fitz): PDF 렌더링
- sentence-transformers (paraphrase-multilingual-MiniLM-L12-v2): 한영 다국어 임베딩
- FAISS: 벡터 유사도 검색
- Groq API (llama-3.1-8b-instant): AI 답변 생성
- python-dotenv: 환경변수 관리

## 파일 구조
- viewer.py: 메인 앱 (전체 로직)
- app.py: 초기 Streamlit 버전 (사용 안 함)
- .env: API 키 (gitignore 처리됨)
- .cache/: PDF 임베딩 캐시 (gitignore 처리됨)
- venv/: 가상환경 (gitignore 처리됨)

## 실행 방법
```bash
/home/ilminkwon/Desktop/pdf-chatbot/venv/bin/python3 /home/ilminkwon/Desktop/pdf-chatbot/viewer.py
```

## 현재 한계
- CPU 전용 환경이라 임베딩 모델 로딩에 시간 걸림 (백그라운드 로딩으로 완화)
- 같은 PDF 열 때는 .cache 폴더의 캐시 사용으로 빠름
- Groq 무료 티어 사용 (답변 속도 1~3초)
