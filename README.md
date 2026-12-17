# CIAP Sentiment Opinion Mining AI

Análisis de sentimientos y minería de opinión sobre **241,145 comentarios** de redes sociales (en inglés) clasificados en tres polaridades (`negativo`, `neutral` y `positivo`). Proyecto desarrollado en equipo de 3 integrantes como parte del **Pre-CIAP**.

* **Aplicación Web:** https://matiasgordon233--ciap-sentiment-distilbert-fastapi-app.us-east.modal.run/
* **Demo (Video):** https://drive.google.com/file/d/1gxAZS36U1TxfOGAthMekWFdvP7EriG6D/view?usp=sharing
* **Modelo en Hugging Face:** https://huggingface.co/matigg23/ciap-distilbert-sentiment

## Stack Tecnológico

* **Lenguaje:** Python 3

* **Manipulación y Análisis de Datos:** Pandas, NumPy

* **Machine Learning Clásico (Baseline):** Scikit-learn (`TfidfVectorizer`, `LogisticRegression`)

* **Deep Learning & NLP:** PyTorch, Hugging Face (`transformers`, `datasets`, `accelerate`) — Modelo `distilbert-base-uncased`

* **Entorno de Desarrollo y Cómputo:** Jupyter Notebook, Google Colab (GPU NVIDIA T4 con precisión mixta `fp16`)

* **Visualización y Serialización:** Matplotlib, Seaborn, Joblib, JSON

* **Interfaz Web y Despliegue:** FastAPI, Uvicorn, HTML/CSS/JavaScript, Render, Modal, Hugging Face Hub

## Resumen de Resultados

Se comparó un modelo lineal clásico (*TF-IDF + Regresión Logística*) contra el *fine-tuning* de un modelo Transformer (*DistilBERT*) sobre el mismo conjunto de prueba (`41,690` registros limpios):

| Modelo | Accuracy | Macro F1 | Recall (Negativo) | Inferencia (ms/comentario) | Entrenamiento | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **TF-IDF + Logistic Regression** *(Baseline)* | 0.7964 | 0.7825 | 0.6563 | ~0.0202 ms (CPU) | 11.14 s | 
| **DistilBERT (`distilbert-base-uncased`)** | **0.8693** | **0.8618** | **0.8115** | ~0.5420 ms (GPU T4) | ~15.1 min (904.5 s) | 

> **Nota sobre tiempos y hardware:** La comparación de velocidad de inferencia involucra distintos entornos y dispositivos (**CPU** en el baseline vs. **GPU T4** en DistilBERT), aunque ambos modelos ofrecen tiempos rápidos en producción.

**Hallazgo clave:** DistilBERT incrementa el **Macro F1 en +7.9 puntos** y eleva el **recall en la clase negativa de 65.6% a 81.2%** (+15.5 puntos frente al baseline), reduciendo significativamente los falsos negativos en críticas implícitas y contextos complejos sin palabras negativas explícitas.

## Arquitectura del Sistema

```mermaid
flowchart LR
    A["Dataset<br/>241,145 comentarios"] --> B["Limpieza y Split 80/20<br/>208,446 únicos"]
    B --> C["Baseline<br/>TF-IDF + LogReg"]
    B --> D["Fine-Tuning<br/>DistilBERT (GPU T4)"]
    C --> E["models/*.joblib"]
    D --> F["Hugging Face Hub<br/>matigg23/ciap-distilbert-sentiment"]
    E --> G["API FastAPI<br/>(Modal / Docker)"]
    F --> G
    G --> H["Web App<br/>Chat, Batch, Explain & Benchmark"]
```

## Estructura del Repositorio

La siguiente estructura corresponde a la rama **`main`** (pipeline de ciencia de datos, datasets, modelos baseline y resultados):

```text
CIAP---Sentiment-Analysis/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── sentiment_data.csv                 # Dataset original (241,145 comentarios)
│   ├── train.csv                          # Conjunto de entrenamiento limpio (80% - 166,756 registros)
│   └── test.csv                           # Conjunto de prueba limpio (20% - 41,690 registros)
├── models/
│   ├── logreg_baseline.joblib             # Modelo entrenado de Regresión Logística
│   └── tfidf_vectorizer.joblib            # Vectorizador TF-IDF ajustado
├── notebooks/
│   ├── 01_limpieza.ipynb                  # Depuración, control de duplicados/conflictos y split estratificado
│   ├── 02_baseline_tfidf_logreg.ipynb     # Vectorización TF-IDF (n-gramas 1,2) + Regresión Logística
│   ├── 03_transformer_comparacion.ipynb   # Fine-tuning de DistilBERT en GPU y comparativa vs. baseline
│   ├── 04_analisis_errores_mejoras.ipynb  # Inspección de falsos negativos, sarcasmo y ruido multilingüe
│   └── 05_topicos_negativos.ipynb         # Extracción de temáticas predominantes en comentarios negativos
└── results/
    ├── metricas_distilbert-base-uncased.json       # Métricas globales y tiempos de inferencia/entrenamiento
    ├── muestra_errores_bert.csv                    # Casos auditados para análisis cualitativo de errores
    └── predicciones_test_distilbert-base-uncased.csv # Predicciones completas sobre el set de prueba
```

La **aplicación e interfaz web** se encuentra en las ramas `feature/interfaz-web` y `feature/interfaz-distilbert`, organizadas de forma orientativa así:

```text
├── backend/
│   └── main.py              # API FastAPI (/api/predict, /api/analyze-batch, /api/explain, /api/dashboard)
├── frontend/
│   ├── index.html           # Interfaz web (Chat, Batch Analysis, Benchmark & Topics)
│   ├── app.js               # Lógica de interacción con la API
│   └── styles.css           # Estilos de la aplicación
├── Dockerfile               # Contenedor con Uvicorn en el puerto 8080
└── modal_app.py             # Despliegue serverless en Modal
```

## Pipeline del Proyecto

1. **Limpieza y Preprocesamiento (`01_limpieza.ipynb`)**

   * Carga de `241,145` registros originales desde `data/sentiment_data.csv` (`Comment`, `Sentiment`).

   * Eliminación de valores nulos (`217`), normalización de apóstrofes y filtrado de textos con menos de 3 palabras (`230,799` registros).

   * Resolución de inconsistencias: eliminación de `31` textos con etiquetas contradictorias y `22,190` duplicados exactos, consolidando **208,446 comentarios únicos**.

   * División estratificada **80 / 20** exportada a `data/train.csv` (`166,756` registros) y `data/test.csv` (`41,690` registros: `9,485` negativos, `13,638` neutrales y `18,567` positivos).

2. **Modelo Baseline (`02_baseline_tfidf_logreg.ipynb`)**

   * Vectorización con `TfidfVectorizer` (`max_features=5000`, `ngram_range=(1, 2)`).

   * Clasificación mediante `LogisticRegression(max_iter=1000, random_state=42)` y serialización de artefactos en `models/`.

3. **Fine-Tuning con Transformer (`03_transformer_comparacion.ipynb`)**

   * Entrenamiento de `distilbert-base-uncased` (3 epochs, `MAX_LEN=128`, `BATCH_SIZE=32`, `LR=2e-5`, precisión mixta `fp16`) con partición de validación del 5% sobre `train` para selección del mejor checkpoint por Macro F1, guardando métricas y predicciones en `results/`.

4. **Análisis de Errores y Minería de Tópicos (`04` y `05`)**

   * **Comparativa de aciertos y correcciones:** Sobre el conjunto de prueba (`41,690`), DistilBERT acierta en **4,449** casos totales (de las 3 clases) donde el baseline falla, frente a **1,409** casos donde ocurre lo inverso. En particular, corrige **1,811** comentarios negativos reales que el baseline fallaba.
   * **Desglose en negativos reales (`9,485`):** DistilBERT acierta **7,697** y falla **1,788** (`18.85%`: `990` predichos como neutral y `798` como positivo).
   * **Alcance y limitaciones:** Modelo enfocado en inglés con un dataset dominado por política india; persisten errores por sarcasmo, contexto mixto, etiquetas discutibles y textos en otros idiomas o alfabetos (como hindi transliterado en `results/muestra_errores_bert.csv`).
   * **Modelado de tópicos (LDA):** Extracción de **5 tópicos** sobre los `9,485` comentarios negativos (Tópico 0: `1,093`; Tópico 1 [apps/quejas técnicas]: `1,622`; Tópico 2: `933`; Tópico 3: `3,397`; Tópico 4: `2,440`), distinguiendo un bloque claro de quejas técnicas/apps frente a temas políticos y de actualidad.

## Despliegue e Interfaz Web

Para demostrar y comparar ambos modelos en tiempo real sin alterar la rama `main`, se desarrolló una aplicación web interactiva con arquitectura desacoplada. La versión principal unifica **DistilBERT** y el **Baseline** en una sola interfaz con selector dinámico de modelo, manteniendo además un despliegue independiente y ligero exclusivo para el baseline:

- **Backend (`FastAPI`):** Expone una API unificada que carga ambos modelos en memoria y ofrece cuatro endpoints principales:
  - `POST /api/predict`: inferencia individual en vivo con selección dinámica entre **DistilBERT** y **Baseline (TF-IDF + LogReg)**, devolviendo polaridad, probabilidades y latencia.
  - `POST /api/analyze-batch`: procesamiento por lotes de archivos `.csv` y `.txt` (hasta 300 reseñas con DistilBERT y 2,000 con Baseline), calculando porcentajes globales y las palabras/frases que cada modelo asocia a cada sentimiento (mediante coeficientes aprendidos en Baseline y evaluación directa en DistilBERT).
  - `POST /api/explain`: explicabilidad a nivel de reseña con margen de certeza e impacto individual por palabra (contribución TF-IDF × peso en Baseline y análisis de sensibilidad *leave-one-out* en DistilBERT).
  - `GET /api/dashboard`: entrega métricas de evaluación, tópicos negativos y muestras de error para ambos modelos.
- **Frontend (`HTML / CSS / JS`):** Interfaz responsiva con selector de modelo sincronizado en toda la app y tres vistas principales:
  - **Sentiment Chat:** análisis interactivo en tiempo real con selector de modelo integrado en la barra de entrada, medidor visual y desglose de probabilidades.
  - **Batch File Analysis:** carga de archivos `.csv`/`.txt` (*drag & drop*), distribución porcentual general, términos clave asociados por el modelo, exportación de resultados a CSV y botón de detalle por reseña (modal con medidor, porcentajes y palabras determinantes).
  - **Benchmark & Topics:** panel comparativo interactivo con métricas de prueba, temáticas predominantes en quejas y muestra de errores de cada modelo.

| Versión | Rama | Plataforma | Origen del Modelo | Demo |
| ----- | ----- | ----- | ----- | ----- |
| **App Unificada** *(DistilBERT + Baseline)* | `feature/interfaz-distilbert` | Modal (2 vCPU / 2 GB RAM) | Hugging Face Hub ([`matigg23/ciap-distilbert-sentiment`](https://huggingface.co/matigg23/ciap-distilbert-sentiment)) + `models/*.joblib` | [Ver Demo](https://matiasgordon233--ciap-sentiment-distilbert-fastapi-app.us-east.modal.run) |


## Instalación y Uso

1. **Clonar el repositorio e instalar dependencias:**

   ```bash
   git clone https://github.com/Mairrch/CIAP---Sentiment-Analysis.git
   cd CIAP---Sentiment-Analysis
   pip install -r requirements.txt
   ```

2. **Ejecución secuencial:**

   * Ejecutar los notebooks `01` y `02` en entorno local para generar los conjuntos limpios en `data/` y los artefactos del baseline en `models/`.

   * Ejecutar `03_transformer_comparacion.ipynb` en **Google Colab con GPU (T4)** para reproducir el entrenamiento y exportar métricas y predicciones en `results/`.

3. **Ejecución de la interfaz web y despliegue (ramas `feature/interfaz-*`):**

   * **Local con Uvicorn:**

     ```bash
     git checkout feature/interfaz-distilbert
     pip install -r requirements.txt
     uvicorn backend.main:app --reload --port 8080
     ```

   * **Con Docker:**

     ```bash
     docker build -t ciap-sentiment .
     docker run -p 8080:8080 ciap-sentiment
     ```

   * **Despliegue en Modal:**

     ```bash
     modal deploy modal_app.py
     ```

## Ramas del Repositorio

* `main`: Pipeline completo de ciencia de datos (notebooks `01` al `05`), datasets procesados, modelos baseline y resultados de evaluación.
* `feature/baseline-tfidf`: Desarrollo del modelo base TF-IDF + Regresión Logística.
* `comparacion-con-transformer`: Fine-tuning de `distilbert-base-uncased` y comparativa contra el baseline.
* `analisis-errores-y-topicos`: Auditoría cualitativa de errores y extracción de tópicos negativos.
* `feature/interfaz-web`: Aplicación web (FastAPI + frontend) conectada al modelo baseline.
* `feature/interfaz-distilbert`: Aplicación web conectada a `matigg23/ciap-distilbert-sentiment`, lista para producción con `Dockerfile` y `modal_app.py`.

## Equipo

Desarrollado bajo **Pre-CIAP** por:

* **Arianna Valeska Reyes Arboleda** — [GitHub](https://github.com/ariannareyesa) | [LinkedIn](https://www.linkedin.com/in/arianna-reyes-arboleda)

* **Niurka María Roca Chévez** — [GitHub](https://github.com/Mairrch) | [LinkedIn](https://www.linkedin.com/in/niurka-roca-622b5930a)

* **Juan Matias Gordon Reyes** — [GitHub](https://github.com/MatiasGordon233) | [LinkedIn](https://www.linkedin.com/in/matiasgordon23/)
