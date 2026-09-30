"""
app_deploy.py

Deployment entry point for public hosting (Render, Fly.io, AWS/Azure trial,
etc). Reads the port from the $PORT environment variable, as required by
most hosting platforms.

For hosting, point the service's start command at:
    python app_deploy.py
or directly at uvicorn:
    uvicorn src.api:app --host 0.0.0.0 --port $PORT
"""

import os

import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("src.api:app", host="0.0.0.0", port=port)
