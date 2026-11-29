FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Whisper weights are baked into the image; changing the model needs a rebuild.
ARG WHISPER_MODEL=base
WORKDIR /app
COPY requirements.txt requirements-whisper.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-whisper.txt
RUN useradd --create-home --uid 10001 medguru && mkdir -p /data /opt/whisper && chown medguru:medguru /data
# Download at build time so transcription never depends on reaching Hugging Face at runtime.
RUN python -c "import sys; from faster_whisper.utils import download_model; download_model(sys.argv[1], cache_dir='/opt/whisper')" "$WHISPER_MODEL" \
    && chown -R medguru:medguru /opt/whisper
COPY app.py auth.py workflows.py classification.py media.py advanced_rota.py dashboard.html ./
USER medguru
ENV MED_GURU_DB=/data/med_guru.db MED_GURU_AUTH_DB=/data/med_guru_auth.db \
    WHISPER_CACHE=/opt/whisper WHISPER_MODEL=$WHISPER_MODEL HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
