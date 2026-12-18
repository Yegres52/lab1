"""Streamlit interface for laboratory work 8."""

from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from search import ImageSearch, open_image


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"

st.set_page_config(page_title="Поиск похожих изображений", layout="wide")
st.title("Поиск похожих изображений")
st.caption("SIFT · мешок визуальных слов · косинусное расстояние")


@st.cache_resource
def load_search(model_time: int, database_time: int, config_time: int) -> ImageSearch:
    return ImageSearch.load(ARTIFACTS)


model_path, database_path, config_path = (ARTIFACTS / name for name in ("kmeans.pkl", "database.csv", "config.json"))
if not all(path.exists() for path in (model_path, database_path, config_path)):
    st.info("Сначала подготовьте базу: `python lab8/prepare.py --download`.")
    st.stop()

try:
    search = load_search(model_path.stat().st_mtime_ns, database_path.stat().st_mtime_ns, config_path.stat().st_mtime_ns)
except (OSError, ValueError) as error:
    st.error(f"Не удалось загрузить базу: {error}")
    st.stop()

st.caption(f"В базе: {len(search.table)} изображений · визуальных слов: {search.model.n_clusters}")
uploaded = st.file_uploader("Загрузите изображение", type=["png", "jpg", "jpeg", "webp", "tiff"])
k = st.number_input("Число результатов K", min_value=1, max_value=len(search.table), value=min(6, len(search.table)))
if uploaded is None:
    st.info("Загрузите изображение, чтобы начать поиск.")
    st.stop()

try:
    query = open_image(uploaded)
except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
    st.error("Не удалось прочитать изображение. Выберите другой файл.")
    st.stop()

st.subheader("Запрос")
st.image(query, width=400)
st.subheader("Похожие изображения")
try:
    matches = search.find(query, int(k))
except ValueError as error:
    st.warning(str(error))
    st.stop()

columns = st.columns(3)
for number, (path, distance) in enumerate(matches, 1):
    with columns[(number - 1) % 3]:
        try:
            st.image(open_image(path), use_container_width=True)
            st.caption(f"{number}. {path.name} · расстояние {distance:.4f}")
        except OSError:
            st.warning(f"Файл {path.name} больше недоступен")
