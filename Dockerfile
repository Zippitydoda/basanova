FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

WORKDIR /home/user/app

COPY --chown=user:user pyproject.toml README.md ./
COPY --chown=user:user src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[ui]"

COPY --chown=user:user app.py ./
COPY --chown=user:user configs ./configs
COPY --chown=user:user .streamlit ./.streamlit

USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    BASANOVA_CONFIG_DIR=/home/user/app/configs \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    MPLCONFIGDIR=/tmp/matplotlib

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:7860/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
