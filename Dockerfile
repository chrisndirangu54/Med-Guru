FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ARG WITH_WHISPER=false
WORKDIR /app
COPY requirements.txt requirements-whisper.txt ./
RUN pip install --no-cache-dir -r requirements.txt && if [ "$WITH_WHISPER" = "true" ]; then pip install --no-cache-dir -r requirements-whisper.txt; fi
RUN useradd --create-home --uid 10001 medguru && mkdir -p /data && chown medguru:medguru /data
COPY app.py auth.py workflows.py classification.py media.py advanced_rota.py dashboard.html ./
USER medguru
ENV MED_GURU_DB=/data/med_guru.db MED_GURU_AUTH_DB=/data/med_guru_auth.db WHISPER_CACHE=/data/whisper
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
