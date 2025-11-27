FROM python:3.9-slim
WORKDIR /app
COPY . /app

RUN apt-get update && apt-get install -y \
    build-essential libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install -e .
RUN python -m unidic download
RUN python melo/init_downloads.py

# Install only what we need for the wrapper API
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn[standard] \
    soundfile \
    pydub \
    openai-whisper

WORKDIR /app
COPY melo/server.py /app/server.py

EXPOSE 3737
#CMD ["python", "./melo/app.py", "--host", "0.0.0.0", "--port", "8888"]
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "3737"]