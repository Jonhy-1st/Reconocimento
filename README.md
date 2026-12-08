# FaceVector local (prototipo)

Aplicación educativa para registrar participantes autorizados y comparar imágenes faciales. El panel permite registrar varias fotos con un nombre o alias opcional, consultar y eliminar participantes, buscar una referencia con una captura de cámara o un archivo y comparar dos fotos directamente. Consulta [la guía de instalación y uso](README_USO.md).

El motor usa **FaceNet con TensorFlow** para generar vectores faciales y OpenCV con YuNet para detectar y alinear rostros. Utiliza pesos preentrenados: **no entrena el modelo con las fotos registradas**, sino que guarda sus vectores de referencia y los compara por similitud coseno.

La similitud no es una probabilidad ni prueba de identidad. El sistema no está validado para decisiones, vigilancia o control de acceso. El umbral inicial de 0.72 es exploratorio y no está calibrado para este modelo y tus imágenes; evalúalo con datos independientes y autorizados antes de interpretar resultados.

YuNet procede de [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet); FaceNet se carga mediante [keras-facenet](https://github.com/faustomorales/keras-facenet), con pesos derivados de [la implementación de FaceNet](https://github.com/davidsandberg/facenet). Revisa las condiciones de uso y procedencia de los pesos y sus datos de entrenamiento antes de redistribuirlos o usarlos comercialmente. Descarga los archivos como explica la guía.

## Componentes

- `app.py`: interfaz Streamlit y flujos de registro, búsqueda y comparación.
- `styles.css` y `.streamlit/config.toml`: presentación y tema de la interfaz.
- `src/model.py`: detección y alineación con YuNet y extracción de vectores con FaceNet y TensorFlow.
- `src/database.py`: almacenamiento SQLite de registros, nombres o alias opcionales y vectores.
- `src/face_comparison.py`: similitud coseno y búsqueda de la referencia más cercana.
- `evaluate.py` y `tests/`: evaluación de pares etiquetados y pruebas unitarias.

Para comprobar el código instalado, ejecuta `python -m unittest discover -s tests -v` desde la carpeta del proyecto.

## Evaluación

Crea un CSV `pairs.csv` con columnas `image_a,image_b,same`: rutas relativas al CSV y etiquetas 1 (misma persona) o 0 (personas diferentes). Ejecuta:

```bash
python evaluate.py --pairs pairs.csv --threshold 0.72
```

Se muestran precisión, recall, F1, exactitud, falsos positivos y falsos negativos, y se genera una matriz de confusión. Usa pares independientes, sin reutilizar fotos ni duplicados entre ajuste y prueba; documenta condiciones, participantes, permisos y limitaciones. No se proporcionan métricas propias porque no hay un conjunto de prueba autorizado.

La base predeterminada es `data/records_facenet.sqlite3`; `FACE_DB_PATH` permite cambiarla. Las bases anteriores `data/records_sface.sqlite3` y `data/records.sqlite3` se conservan, pero sus vectores son incompatibles: registra nuevamente las fotos. La aplicación rechaza bases antiguas con vectores o bases marcadas con otro modelo. Las fotos no se guardan; los nombres o alias y los vectores sí se almacenan en la base local. Protege esa base, pues contiene datos biométricos sensibles.
