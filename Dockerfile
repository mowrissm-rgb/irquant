# IRQuant on Hugging Face Spaces (Docker SDK). Every dependency has a
# prebuilt wheel, so the build only downloads; nothing compiles.
FROM python:3.12-slim

# OpenCV (used by the OCR that reads axis labels from graph pictures) needs these
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

# Download the demo reference library from the NIST Chemistry WebBook
# and generate the demo inputs (neither is stored in the repository; see README).
RUN python scripts/build_library.py && python scripts/make_examples.py

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
