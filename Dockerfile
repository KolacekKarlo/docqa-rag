FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY data ./data
ENV DOCQA_DOCS_DIR=/app/data/docs

# Pass ANTHROPIC_API_KEY at runtime to enable Claude answers (docker run -e ANTHROPIC_API_KEY ...).
# Without it the app still works and returns extracted passages.
EXPOSE 8000
CMD ["docqa", "serve", "--host", "0.0.0.0", "--port", "8000"]
