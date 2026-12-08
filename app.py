import streamlit as st

from src.database import FaceDatabase
from src.face_comparison import best_match, similarity_percent
from src.face_detection import FaceNotFoundError, detect_face
from src.image_processing import decode_image, prepare_face
from src.model import FaceEmbedder


st.set_page_config(page_title="Comparación facial local", page_icon="🔎")
st.title("Comparación facial local")
st.warning("Prototipo educativo. La similitud no verifica identidad ni debe usarse para decisiones. MobileNetV2 no está entrenado para reconocimiento facial.")
db = FaceDatabase()


@st.cache_resource
def load_embedder():
    return FaceEmbedder()


try:
    embedder = load_embedder()
except Exception as exc:
    st.error(f"No se pudo cargar el extractor TensorFlow: {exc}")
    st.stop()

register_tab, analyze_tab, records_tab = st.tabs(["Registro", "Análisis", "Registros"])

with register_tab:
    st.subheader("Registrar participante autorizado")
    st.caption("Sube fotos frontales de una sola persona. El consentimiento debe cubrir el procesamiento biométrico local.")
    uploads = st.file_uploader("Fotografías autorizadas", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="registration")
    consent = st.checkbox("Confirmo que la persona participante autorizó el uso de estas fotos para esta prueba.")
    if st.button("Procesar y registrar", disabled=not uploads or not consent):
        vectors, errors = [], []
        for upload in uploads:
            try:
                face = detect_face(decode_image(upload.getvalue()))
                vectors.append(embedder.embed(prepare_face(face)))
            except (ValueError, RuntimeError) as exc:
                errors.append(f"{upload.name}: {exc}")
        for error in errors:
            st.warning(error)
        if vectors:
            st.success(f"Registro creado: {db.add_person(vectors)} ({len(vectors)} foto(s) procesada(s)). Las fotos no se guardaron.")

with analyze_tab:
    st.subheader("Analizar una imagen")
    st.caption("Se procesa el rostro detectado de mayor tamaño. La imagen no se guarda.")
    uploaded = st.file_uploader("Imagen para comparar", type=["jpg", "jpeg", "png"], key="query")
    threshold = st.slider("Umbral de similitud coseno (exploratorio)", 0.0, 1.0, 0.72, 0.01)
    if uploaded and st.button("Analizar"):
        try:
            image = decode_image(uploaded.getvalue())
            face = detect_face(image)
            st.image(face, channels="BGR", caption="Recorte facial detectado; no se conserva")
            vector = embedder.embed(prepare_face(face))
            match = best_match(vector, db.embeddings(), threshold)
            if match:
                st.metric("Similitud (escala coseno, no probabilidad)", f"{match[1]:.1f}%")
                st.write(f"Coincidencia probable en este prototipo: `{match[0]}`")
            elif db.embeddings():
                st.metric("Mejor similitud (no supera el umbral)", f"{max(similarity_percent(vector, saved) for _, saved in db.embeddings()):.1f}%")
                st.write("Sin coincidencia según el umbral exploratorio.")
            else:
                st.info("Análisis insuficiente: aún no hay registros.")
        except FaceNotFoundError as exc:
            st.warning(f"Análisis insuficiente: {exc}")
        except ValueError as exc:
            st.error(str(exc))

with records_tab:
    st.subheader("Registros locales")
    records = db.list_records()
    if not records:
        st.info("No hay registros.")
    for record_id, count in records:
        left, right = st.columns([3, 1])
        left.write(f"`{record_id}` — {count} embedding(s)")
        if right.button("Eliminar", key=f"delete_{record_id}"):
            db.delete_person(record_id)
            st.rerun()
