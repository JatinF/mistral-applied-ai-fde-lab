# Not built on the workstation. Docker is not installed there.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home --uid 65532 assist
USER assist
EXPOSE 8772
CMD ["python", "-m", "assist_lab", "--host", "0.0.0.0", "--port", "8772"]
