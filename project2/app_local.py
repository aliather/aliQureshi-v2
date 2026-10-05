"""
app_local.py

Local development entry point for the API + web interface.
Run with:
    python app_local.py

Then open http://localhost:8000 in a browser, or POST to
http://localhost:8000/recommend
"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
