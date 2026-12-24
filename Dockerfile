FROM python:3.14-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install .
COPY configs ./configs
COPY .streamlit ./.streamlit
EXPOSE 8000 8501
CMD ["uvicorn", "recoflow.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
