FROM python:3.14-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY pyproject.toml README.md requirements-cpu.lock ./
COPY src ./src
RUN python -m pip install -r requirements-cpu.lock \
    && python -m pip install . --no-deps
COPY configs ./configs
COPY .streamlit ./.streamlit
EXPOSE 8000 8501
CMD ["uvicorn", "recoflow.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
