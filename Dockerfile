# Use a lightweight Python image
FROM python:3.10-slim

# Create and switch to the app directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project files
COPY . .

# Make Python output unbuffered (logs show up immediately)
ENV PYTHONUNBUFFERED=1

# Optional: expose a default port (useful locally; Render uses $PORT internally)
EXPOSE 5000

# Start the app with gunicorn
# - Uses $PORT if Render sets it
# - Falls back to 5000 when running locally (docker run -p 5000:5000 ...)
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5000} app:app --workers 2"]
