FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 将当前目录的依赖文件复制到容器中
COPY requirements.txt .

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt

# 安装 Playwright 所需的浏览器内核及系统依赖（如果你们不再使用旧的爬虫逻辑，这步可以去掉以减小镜像体积）
RUN playwright install chromium
RUN playwright install-deps

# 将项目代码复制到容器中
COPY . .

# 暴露 FastAPI 的运行端口
EXPOSE 8000

# 启动服务，绑定 0.0.0.0 使得外部可以访问
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]