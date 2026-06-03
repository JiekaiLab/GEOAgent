# Dockerfile (包含模型下载)
FROM continuumio/miniconda3:latest

# 安装系统依赖与 Ollama
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://ollama.com/install.sh | sh

# 设置工作目录
WORKDIR /workspace

# 复制 conda 环境文件并创建环境
COPY environment.yml /workspace/environment.yml
RUN conda env create -f environment.yml

# 将 conda 环境的 bin 及 Ollama 路径加入环境变量
ENV PATH="/opt/conda/envs/langchain/bin:/usr/local/bin:$PATH"

# 让 bash 登录时自动激活 conda 环境
RUN echo "conda activate langchain" >> ~/.bashrc

# 下载 nomic-embed-text-v2-moe 模型（Ollama 服务需要在后台运行）
# 启动 Ollama 服务，等待就绪，拉取模型，然后停止服务（或者不停止，但后续 CMD 会重新启动）
RUN ollama serve & \
    sleep 5 && \
    ollama pull nomic-embed-text-v2-moe && \
    ollama list

# 容器启动时：后台启动 Ollama 服务，然后进入交互式 bash
CMD bash -c "ollama serve & exec bash"