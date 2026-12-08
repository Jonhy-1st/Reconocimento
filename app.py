from pathlib import Path

import streamlit as st

from src.database import FaceDatabase
from src.face_comparison import best_match, cosine_similarity, similarity_percent
from src.image_processing import decode_image
from src.model import FaceEmbedder

st.set_page_config(page_title="FaceVector local", page_icon="🔎", layout="wide")
style = Path(__file__).with_name("styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)
st.markdown(
    '<div class="brand"><span class="brand-mark" aria-hidden="true">◉</span>'
    '<div><p class="brand-name">Face<span>Vector</span></p>'
    '<p class="brand-subtitle">ESTUDIO FACIAL · LOCAL</p></div></div>',
    unsafe_allow_html=True,
)
st.title("Tu panel de reconocimiento")
st.caption("Gestiona participantes y compara imágenes en un solo lugar.")
st.warning("Prototipo sin validar: la similitud no confirma identidad. Motor: FaceNet con TensorFlow y detección YuNet.")
db = FaceDatabase(model_id="facenet-20180402-yunet-2023mar")


@st.cache_resource
def load_embedder():
    return FaceEmbedder()


def extract(upload):
    return load_embedder().extract(decode_image(upload.getvalue()))


panel, register, recognize, compare = st.tabs(["Panel", "Registrar participante", "Reconocimiento", "Comparador"])

with panel:
    st.header("Participantes")
    records = db.list_records()
    labels = db.labels()
    first, second = st.columns(2)
    first.metric("Participantes registrados", len(records))
    second.metric("Fotos de referencia procesadas", sum(count for _, count in records))
    if not records:
        st.info("Todavía no hay participantes. Registra una persona para comenzar.")
    for record_id, count in records:
        left, middle, right = st.columns([3, 2, 1])
        left.write(labels.get(record_id, record_id))
        middle.write(f"{count} foto(s) · `{record_id}`")
        if right.button("Eliminar", key=f"delete_{record_id}"):
            db.delete_person(record_id)
            st.rerun()

with register:
    st.header("Registrar participante")
    st.caption("Sube fotos de una sola persona que haya autorizado su uso. Las imágenes no se guardan.")
    name = st.text_input("Nombre o alias (opcional)", max_chars=100)
    uploads = st.file_uploader("Fotos de referencia", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    consent = st.checkbox("Confirmo que la persona autorizó el uso de sus fotos y datos biométricos para esta prueba.")
    if st.button("Registrar", disabled=not uploads or not consent, type="primary"):
        vectors = []
        for upload in uploads:
            try:
                _, vector = extract(upload)
                vectors.append(vector)
            except (ValueError, RuntimeError) as exc:
                st.warning(f"{upload.name}: {exc}")
        if vectors:
            record_id = db.add_person(vectors, name)
            st.success(f"Participante registrado: {name.strip() or record_id}. Se procesaron {len(vectors)} foto(s).")

with recognize:
    st.header("Reconocimiento")
    st.caption("Captura una foto o selecciona un archivo para compararlo con las referencias guardadas.")
    source = st.radio("Origen de la imagen", ["Cámara", "Archivo"], horizontal=True)
    uploaded = st.camera_input("Tomar foto") if source == "Cámara" else st.file_uploader("Selecciona una imagen", type=["jpg", "jpeg", "png"], key="query")
    threshold = st.slider("Umbral coseno exploratorio (requiere calibración)", 0.0, 1.0, 0.72, 0.001, format="%.3f")
    if st.button("Buscar en participantes", disabled=uploaded is None, type="primary"):
        records = db.embeddings()
        if not records:
            st.info("Registra al menos un participante primero.")
        else:
            try:
                face, vector = extract(uploaded)
                st.image(face, channels="BGR", caption="Rostro procesado", width=180)
                match = best_match(vector, records, threshold)
                if match:
                    st.metric("Similitud (no es probabilidad)", f"{match[1]:.1f}%")
                    st.write(f"Referencia que alcanza el umbral: **{db.labels().get(match[0], match[0])}**")
                else:
                    score = max(similarity_percent(vector, saved) for _, saved in records)
                    st.metric("Mejor similitud (no alcanza el umbral)", f"{score:.1f}%")
                    st.info("Ninguna referencia alcanzó el umbral.")
            except (ValueError, RuntimeError) as exc:
                st.warning(str(exc))

with compare:
    st.header("Comparador de imágenes")
    st.caption("Compara dos fotos autorizadas sin guardarlas ni crear un participante.")
    left, right = st.columns(2)
    with left:
        image_a = st.file_uploader("Primera foto", type=["jpg", "jpeg", "png"], key="compare_a")
    with right:
        image_b = st.file_uploader("Segunda foto", type=["jpg", "jpeg", "png"], key="compare_b")
    if st.button("Comparar fotos", disabled=not image_a or not image_b, type="primary"):
        try:
            face_a, vector_a = extract(image_a)
            face_b, vector_b = extract(image_b)
            left.image(face_a, channels="BGR", caption="Rostro 1", width=180)
            right.image(face_b, channels="BGR", caption="Rostro 2", width=180)
            score = cosine_similarity(vector_a, vector_b)
            st.metric("Similitud (no es probabilidad)", f"{(score + 1) * 50:.1f}%")
            st.caption(f"Coseno: {score:.3f}. El resultado no verifica identidad.")
        except (ValueError, RuntimeError) as exc:
            st.warning(str(exc))
