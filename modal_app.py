import sys
import modal

app = modal.App("ciap-sentiment-distilbert")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .run_commands("pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu")
    .pip_install(
        "fastapi",
        "uvicorn[standard]",
        "pandas",
        "transformers>=4.40.0",
        "safetensors>=0.4.0",
        "huggingface_hub>=0.23.0",
    )
    .env({"HF_HOME": "/root/.cache/huggingface"})
    .run_commands(
        "python -c \"from transformers import AutoTokenizer, AutoModelForSequenceClassification; "
        "m='matigg23/ciap-distilbert-sentiment'; "
        "AutoTokenizer.from_pretrained(m); "
        "AutoModelForSequenceClassification.from_pretrained(m)\""
    )
    .add_local_dir("backend", remote_path="/root/app/backend")
    .add_local_dir("frontend", remote_path="/root/app/frontend")
    .add_local_dir("results", remote_path="/root/app/results")
)


@app.function(image=image, memory=2048, cpu=2.0)
@modal.asgi_app()
def fastapi_app():
    sys.path.insert(0, "/root/app")
    from backend.main import app as web_app

    return web_app
