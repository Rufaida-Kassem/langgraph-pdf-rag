FROM python:3.13-slim

# Add packages for more OCR languages, for example "tesseract-ocr-eng tesseract-ocr-ara".
ARG OCR_PACKAGES="tesseract-ocr-eng"
# Set to 1 to also install the GPU audiobook stack (Tashkeel diacritizer + SILMA TTS).
ARG INSTALL_AUDIOBOOK=0
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr $OCR_PACKAGES ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt requirements-app.txt requirements-audiobook.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt \
    && if [ "$INSTALL_AUDIOBOOK" = "1" ]; then pip install --no-cache-dir -r requirements-audiobook.txt; fi

COPY rag_workflow rag_workflow
COPY streamlit_app.py .
COPY .streamlit .streamlit
COPY sample.pdf .

# Run without root rights. Accounts, Chroma indexes and OCR cache live in /data.
RUN useradd --create-home appuser && mkdir /data && chown appuser /data
USER appuser
ENV DATA_DIR=/data
VOLUME /data
EXPOSE 8501

HEALTHCHECK --start-period=30s CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://localhost:8501/_stcore/health')"]
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.headless=true"]
