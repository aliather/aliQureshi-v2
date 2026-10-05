# Container for hosting the web app (used by the Hugging Face Space; also
# works on Render or any Docker host). Model assets are downloaded from the
# Hugging Face Hub repo in ASSETS_DIR at startup.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PORT=7860 \
    ASSETS_DIR=aliaq/fashion-recommender-assets
WORKDIR /home/user/app

COPY --chown=user requirements.publish.txt .
RUN pip install --no-cache-dir --user -r requirements.publish.txt

COPY --chown=user app_deploy.py .
COPY --chown=user src ./src
COPY --chown=user static ./static

EXPOSE 7860
CMD ["python", "app_deploy.py"]
