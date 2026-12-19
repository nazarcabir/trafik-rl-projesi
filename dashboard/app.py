"""Streamlit player for the recorded SUMO simulation."""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.config import load_config, resolve_path


def main() -> None:
    st.set_page_config(
        page_title="Trafik Simülasyonu",
        layout="wide",
        initial_sidebar_state="collapsed",
        menu_items={"Get Help": None, "Report a bug": None, "About": None},
    )
    video_path = resolve_path(load_config()["paths"]["comparison_video_path"])
    if video_path.is_file():
        st.video(str(video_path))
    else:
        st.error("Simülasyon videosu bulunamadı.")


if __name__ == "__main__":
    main()
