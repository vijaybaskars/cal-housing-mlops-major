FROM python:3.12-slim

WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and models
COPY src/ ./src/
COPY models/ ./models/

# Set Python path
ENV PYTHONPATH=/app

# Run predict.py by default
CMD ["python", "src/predict.py"]