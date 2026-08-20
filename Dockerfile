FROM python:3.12-slim

WORKDIR /app

# README.md and app/ are both part of the build, not extras: pyproject declares
# readme = "README.md", so hatchling fails with "Readme file does not exist"
# without it, and packages = ["app"] silently produces a wheel with no modules if
# the source is copied in afterwards. Copying pyproject.toml alone used to make
# `docker compose up` fail during the image build.
COPY pyproject.toml README.md ./
COPY app/ app/

RUN pip install --no-cache-dir .

EXPOSE 8000

# 0.0.0.0 inside the container is what lets compose publish the port. There is no
# authentication, so publish it only where you trust the network.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
