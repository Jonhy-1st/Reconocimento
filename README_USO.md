# Guía de instalación y uso

Necesitas Python 3.11 o posterior. En una terminal abierta en esta carpeta ejecuta:

```powershell
python -m pip install -r requirements.txt
```

Descarga el detector YuNet de OpenCV Zoo y guárdalo en `models`:

- [face_detection_yunet_2023mar.onnx](https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)

Descarga [los pesos FaceNet de keras-facenet](https://github.com/faustomorales/keras-facenet/releases/download/v0.3.1/20180402-114759-weights.h5) y guárdalos como `models/20180402-114759/20180402-114759-weights.h5` (aproximadamente 91 MB). El paquete verifica su integridad al cargarlo. Revisa las condiciones de uso de los pesos y datos de entrenamiento.

## Abrir la aplicación

Desde la carpeta del proyecto, ejecuta:

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Si preparaste el Python portátil en la carpeta `.python` de este proyecto, puedes usar en su lugar:

```powershell
.\.python\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Abre [http://127.0.0.1:8501](http://127.0.0.1:8501), o la dirección que indique la terminal. Para detener la aplicación, presiona `Ctrl+C` en esa terminal.

## Registrar y comparar

1. En **Registrar participante**, escribe un nombre o alias opcional y selecciona una o varias fotos de la misma persona.
2. Confirma que la persona autorizó el uso de sus fotos y datos biométricos; pulsa **Registrar**.
3. En **Panel**, consulta los participantes y el número de fotos procesadas. Puedes eliminarlos desde ahí.
4. En **Reconocimiento**, elige **Cámara** o **Archivo**, proporciona una imagen y pulsa **Buscar en participantes**. Si usas cámara, autoriza su uso en el navegador.
5. En **Comparador**, selecciona dos fotos autorizadas y pulsa **Comparar fotos**. Esta comparación no crea registros.

Al cambiar el umbral coseno en **Reconocimiento** cambia qué referencias lo alcanzan. El porcentaje mostrado se calcula a partir del coseno; no es el mismo valor que el umbral ni una probabilidad de identidad.

Si usabas la versión anterior, vuelve a registrar las fotos: los vectores antiguos no son compatibles con FaceNet. Las bases anteriores permanecen intactas en `data/records.sqlite3` y `data/records_sface.sqlite3`; la nueva se crea en `data/records_facenet.sqlite3`. Si definiste `FACE_DB_PATH`, cambia esa variable para apuntar a una base nueva.

Solo se procesa el rostro detectado de mayor tamaño. El umbral de 0.72 es exploratorio y requiere evaluación y ajuste con imágenes autorizadas. El sistema puede equivocarse y no debe utilizarse para tomar decisiones sobre personas. Las fotos no se conservan, pero los nombres o alias y vectores se guardan en la base local. Esa base contiene datos biométricos sensibles y debe protegerse.

La aplicación usa FaceNet con TensorFlow y detección YuNet con OpenCV. El modelo está preentrenado; registrar fotos guarda vectores, no entrena el modelo.

## Si algo falla

- Si aparece un aviso de modelos faltantes, comprueba que YuNet y los pesos FaceNet estén en las rutas indicadas arriba.
- Si la cámara no aparece, revisa los permisos del navegador y prueba la opción **Archivo**.
- Si no detecta un rostro, prueba una imagen frontal, enfocada y bien iluminada.
- Si falta una dependencia, repite la instalación con el mismo intérprete que usas para abrir la aplicación.
