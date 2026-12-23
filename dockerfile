# Build the GEOAgent environment with the Ollama embedding model.
FROM continuumio/miniconda3:latest

# Install system dependencies and Ollama.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://ollama.com/install.sh | sh

# Mount the application source here when running the container.
WORKDIR /workspace

# Create the Conda environment.
COPY environment.yml /workspace/environment.yml
RUN conda env create -f environment.yml

# Make the Conda environment and Ollama available on PATH.
ENV PATH="/opt/conda/envs/langchain/bin:/usr/local/bin:$PATH"

# Activate the environment in interactive Bash sessions.
RUN echo "conda activate langchain" >> ~/.bashrc

# Start Ollama during the build to download the embedding model.
RUN ollama serve & \
    sleep 5 && \
    ollama pull nomic-embed-text-v2-moe && \
    ollama list

# Start Ollama in the background and open an interactive shell.
CMD bash -c "ollama serve & exec bash"
