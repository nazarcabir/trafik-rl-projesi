FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    SUMO_HOME=/opt/sumo \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libgl1 libglib2.0-0 libgomp1 libfontconfig1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements.txt eclipse-sumo==1.28.0 sumo-data==1.28.0 \
    && ln -s "$(python -c 'from importlib.util import find_spec; print(next(iter(find_spec("sumo").submodule_search_locations)))')" /opt/sumo

# The SUMO release links several X11 libraries even when called without a GUI.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libatomic1 libxrender1 libxrandr2 libxcursor1 libxi6 libxinerama1 libxft2 libxss1 libsm6 libice6 libglu1-mesa \
    && rm -rf /var/lib/apt/lists/* \
    && ldd /opt/sumo/bin/sumo && sumo --version && python -m pip check

COPY . /app
EXPOSE 8501
HEALTHCHECK --interval=20s --timeout=5s --start-period=15s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
