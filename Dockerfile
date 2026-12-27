FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr-eng tesseract-ocr libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m reader
COPY app.py api.py ./
COPY documind/ documind/
COPY examples/ examples/
COPY reports/ reports/
COPY .streamlit/config.toml .streamlit/config.toml
USER reader
EXPOSE 8501 8000
CMD ["streamlit","run","app.py","--server.address=0.0.0.0"]
