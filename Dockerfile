FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake g++ && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY cpp ./cpp
COPY tests ./tests
COPY main.py README.md ./

RUN pip install --no-cache-dir -e ".[dev]" pybind11 && \
    mkdir -p cpp/build && cd cpp/build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())") && \
    cmake --build . -j2

CMD ["pytest", "-q"]
