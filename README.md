# Reconocimiento facial (prototipo local)

¿Solo quieres saber cómo abrir y usar la aplicación? Lee la [guía sencilla de uso](README_USO.md).

Aplicación educativa para detectar un rostro y comparar su representación con registros locales cuyos participantes hayan dado autorización. **No es un sistema validado para identificar personas ni debe usarse para decisiones, vigilancia o control de acceso.** El porcentaje es una transformación de distancia entre vectores, no una probabilidad de identidad.

## Arquitectura y dependencias

- `src/face_detection.py`: detección frontal con Haar Cascade de OpenCV y recorte.
- `src/image_processing.py`: carga, preparación y normalización.
- `src/model.py`: representación de imagen con MobileNetV2 de Keras (pesos ImageNet); reemplazable por un modelo facial de embeddings compatible.
- `src/face_comparison.py`: distancia coseno, escala de similitud y umbral configurable.
- `src/database.py`: registros y vectores en SQLite; no conserva las fotos originales.
- `app.py`: interfaz Streamlit; `evaluate.py`: evaluación de pares etiquetados.

### Elección del extractor

Keras ofrece MobileNetV2 preentrenado para predicción y extracción de características generales ([documentación de Keras](https://keras.io/api/applications/)); se eligió para que el prototipo TensorFlow funcione sin entrenar desde cero. Eso no lo hace adecuado para reconocer identidades. FaceNet, en cambio, aprende representaciones diseñadas para verificación y agrupamiento facial ([artículo original](https://openaccess.thecvf.com/content_cvpr_2015/papers/Schroff_FaceNet_A_Unified_2015_CVPR_paper.pdf)). Para un uso de investigación más serio, sustituya el extractor por un modelo facial con licencia y procedencia de pesos verificadas, y evalúelo con participantes autorizados; no interprete las cifras de este prototipo como resultados de FaceNet.

Requisitos: Python 3.11+ (probado aquí con Python 3.12). Instalar con `python -m pip install -r requirements.txt`. Para MobileNetV2 con pesos ImageNet se necesita conexión la primera vez que se carga el modelo. `tensorflow` puede requerir ajustes según plataforma; consulte sus instrucciones oficiales si la instalación falla.

## Uso

Ejecutar `streamlit run app.py`. En **Registro**, ingrese fotos de una persona y confirme que cuenta con autorización. Se asigna un ID aleatorio y se guarda un embedding por foto. En **Análisis**, cargue una imagen; el sistema detecta el rostro, calcula su embedding y lo compara con los registros. El umbral inicial es configurable y solo sirve para explorar el comportamiento: calibre con datos propios autorizados antes de interpretar resultados.

La base se crea en `data/records.sqlite3` (se puede cambiar con `FACE_DB_PATH`). Eliminar un registro borra sus vectores. Los archivos cargados se procesan en memoria y no se guardan como historial. Proteja el directorio `data`: los embeddings también son datos biométricos sensibles. Evite subir fotos de menores u otras personas sin autorización clara; no publique ni comparta la base. No incluya nombres públicos. Si una imagen contiene varios rostros, el detector usa el recorte de mayor tamaño.

## Datos y evaluación

No se incluyen imágenes ni pesos de reconocimiento facial. Use fotos propias con autorización documentada o un conjunto cuya licencia permita expresamente esta finalidad; anote fuente, licencia, fecha, autorización y restricciones fuera de este repositorio. Organice el material en `dataset/persona_001/`, etc. Separe por persona entre entrenamiento/ajuste y prueba, o use pares de prueba independientes; nunca use la misma foto (ni duplicados) en ambos lados de una comparación. Las imágenes no se recopilan desde buscadores o redes sociales.

Para evaluar, cree `pairs.csv` con columnas `image_a,image_b,same` (rutas a imágenes y etiqueta 1/0), y ejecute `python evaluate.py --pairs pairs.csv --threshold 0.72`. Reporta precisión, recall, F1, matriz de confusión y falsos positivos/negativos. La evaluación recorre los pares disponibles; no es una métrica de calidad poblacional. No se presentan métricas aquí porque no hay un conjunto autorizado provisto. Repita por condiciones de luz/ángulo y documente la cantidad y composición de participantes, separando personas entre ajuste y prueba.

## Limitaciones

MobileNetV2 se entrena para clasificación general de objetos, no para distinguir identidades. Sus vectores pueden producir comparaciones ejecutables, pero no se validaron como embeddings faciales; por eso sus resultados son experimentales y no acreditan identidad. Para investigación de verificación facial se requiere sustituir `src/model.py` por un modelo facial apropiadamente licenciado y evaluar umbral, falsos positivos y falsos negativos en datos autorizados representativos. La detección Haar puede fallar con perfiles, oclusiones y condiciones difíciles. No trate coincidencias como certeza.
