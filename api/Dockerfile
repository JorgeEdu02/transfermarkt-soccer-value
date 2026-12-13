FROM python:3.14-slim
ENV SQLITE_PATH=/data/demo.db PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/home/service
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd -m service && mkdir /data && chown service /data
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY *.py ./api/
USER service
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/salud',timeout=10)"
CMD ["python","-m","uvicorn","api.main:app","--host","0.0.0.0","--port","8000"]
