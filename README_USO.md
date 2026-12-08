# Guía sencilla para usar la aplicación

Esta guía explica cómo abrir la aplicación y probarla con fotos autorizadas.

## 1. Preparar la aplicación

Necesitas tener Python 3.11 o una versión más nueva instalado.

Abre una terminal en la carpeta del proyecto y ejecuta:

```bash
python -m pip install -r requirements.txt
```

La primera vez, TensorFlow puede descargar los archivos del modelo. Para eso hace falta conexión a internet.

## 2. Abrir la aplicación

En la misma terminal, ejecuta:

```bash
streamlit run app.py
```

Se abrirá una página en el navegador. Si no se abre automáticamente, copia en el navegador la dirección que muestra la terminal. Normalmente es `http://localhost:8501`.

## 3. Registrar una persona

1. Abre la pestaña **Registro**.
2. Selecciona una o varias fotos claras, de frente y de la misma persona.
3. Marca la casilla de autorización solo si la persona aceptó que se usen sus fotos.
4. Pulsa **Procesar y registrar**.
5. Guarda el identificador que aparece si quieres reconocer ese registro después.

La aplicación guarda los vectores numéricos de las fotos en una base local. No guarda las fotos originales. Si una foto no tiene un rostro que pueda detectar, la aplicación mostrará un aviso.

## 4. Analizar una foto

1. Abre la pestaña **Análisis**.
2. Selecciona la foto que quieres comparar.
3. Ajusta el umbral solo si estás haciendo pruebas; puedes dejar el valor inicial.
4. Pulsa **Analizar**.
5. Lee el resultado y el porcentaje mostrado.

Si la foto tiene varios rostros, se usa el rostro de mayor tamaño. Si no se detecta ninguno, el análisis no puede continuar.

## 5. Ver o eliminar registros

En la pestaña **Registros** puedes ver los identificadores guardados y cuántas fotos se procesaron para cada uno. Pulsa **Eliminar** para borrar un registro y sus vectores.

## Qué significa el porcentaje

El porcentaje es una comparación matemática entre vectores. **No es la probabilidad de que dos fotos sean de la misma persona ni confirma una identidad.** El modelo incluido es general y no fue entrenado para reconocer personas. Usa esta aplicación solo como prototipo educativo y no para tomar decisiones sobre alguien.

Usa únicamente fotos de personas que hayan autorizado su uso. No subas fotos de otras personas sin permiso. Las fotos no se guardan, pero la base local contiene datos biométricos: no la compartas. Se encuentra en `data/records.sqlite3`.

## Si algo falla

- Si un comando no se reconoce, confirma que Python está instalado y abre una terminal nueva.
- Si falta una dependencia, vuelve a ejecutar `python -m pip install -r requirements.txt`.
- Si no se detecta el rostro, prueba una foto frontal, enfocada y con buena iluminación.
- Para detener la aplicación, vuelve a la terminal y presiona `Ctrl+C`.
