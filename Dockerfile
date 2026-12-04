# Dockerfile: the image for the Tokenizer Tax study on Nautilus, built by GitLab CI/CD with Kaniko.
# It holds the code and every package the Jobs need: data preparation, and the grid with the CUDA 13 build of torch (GPU nodes need driver 580 or newer).
FROM python:3.12.9-slim

# Print Python output at once, so kubectl logs is live
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# The package lists first: this layer is rebuilt only when they change, not at every code change
COPY requirements.txt requirements-image.txt ./
RUN pip install --no-cache-dir --root-user-action=ignore -c requirements.txt -r requirements-image.txt

# matplotlib for the analysis Job's figures (pinned in requirements.txt), in a small layer of its own so the large layer above stays cached
RUN pip install --no-cache-dir --root-user-action=ignore -c requirements.txt matplotlib

# Then the code
COPY . .

# The commit this image was built from, given by the pipeline (--build-arg), so every run can record which code it ran.
# Placed after the code, so a new commit never rebuilds the package layer.
ARG CODE_COMMIT=unknown
ENV CODE_COMMIT=$CODE_COMMIT

# What a container runs when the Job gives no command of its own
CMD ["python", "scripts/prepare_data.py"]
