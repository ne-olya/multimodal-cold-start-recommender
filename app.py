from pathlib import Path

import streamlit as st

from coldstartrec.model import Recommender

st.set_page_config(page_title="ColdStartRec", layout="wide")
st.title("ColdStartRec")
artifact_dir = st.sidebar.text_input("Артефакты", "artifacts/default")
if Path(artifact_dir, "item_embeddings.npy").exists():
    model = Recommender.load(artifact_dir)
    selected = st.multiselect(
        "Выберите понравившиеся товары",
        model.item_ids.tolist(),
        format_func=lambda x: model.metadata.get(x, {}).get("title", x),
    )
    if selected:
        st.subheader("Персональные рекомендации")
        columns = st.columns(5)
        for i, (item_id, score) in enumerate(model.recommend(selected, 10, True, 0.15)):
            meta = model.metadata[item_id]
            with columns[i % 5]:
                if Path(meta["image_path"]).exists():
                    st.image(meta["image_path"], use_container_width=True)
                st.write(meta["title"])
                st.caption(f"{meta['category']} · {score:.3f}")
else:
    st.info("Постройте item embeddings командой coldstartrec-build")
