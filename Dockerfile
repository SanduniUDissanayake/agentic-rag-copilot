FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Hugging Face Spaces runs containers as uid 1000
RUN useradd -m -u 1000 user
USER user

# One model cache for build and runtime. llama-index's HuggingFaceEmbedding
# ignores HF_HOME and passes cache_folder=LLAMA_INDEX_CACHE_DIR (default
# ~/.cache/llama_index) to SentenceTransformer, so point it at the same hub dir.
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    LLAMA_INDEX_CACHE_DIR=/home/user/.cache/huggingface/hub
WORKDIR /home/user/app

COPY --chown=user requirements-docker.txt .
RUN pip install --no-cache-dir --user -r requirements-docker.txt

# Bake the embedding model into the image (as uid 1000, into HF_HOME)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Fail the build if the app's own loading path cannot find the model offline
RUN HF_HUB_OFFLINE=1 python -c "from llama_index.embeddings.huggingface import HuggingFaceEmbedding; e = HuggingFaceEmbedding(model_name='BAAI/bge-small-en-v1.5', device='cpu'); print('offline embed ok', len(e.get_text_embedding('hi')))"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY --chown=user core.py api.py app.py tools.py ui_assets.py ui_helpers.py start.sh ./
COPY --chown=user llm/ ./llm/
COPY --chown=user .streamlit/ ./.streamlit/
COPY --chown=user storage/ ./storage/

# Guard against CRLF if the script was checked out on Windows
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

EXPOSE 7860
CMD ["./start.sh"]
