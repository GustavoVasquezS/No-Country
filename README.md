# 🎯 SentimentAPI - API de Análisis de Sentimientos en Español

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)

## 📋 Descripción del Proyecto

**SentimentAPI** es una solución completa para el análisis de sentimientos de feedback de clientes en español. La API recibe textos (comentarios, reseñas, tweets) y devuelve una clasificación de sentimiento junto con su probabilidad asociada.

### Clasificaciones disponibles:
- ✅ **Positive** (Positivo)
- ❌ **Negative** (Negativo)
- ⚪ **Neutral** (Neutro)

> **Nota:** El dataset original contiene únicamente etiquetas "Positive" y "Negative". Sin embargo, durante el proceso de entrenamiento se implementó una lógica de clasificación basada en palabras clave que permite generar la categoría **Neutral** para textos que no presentan una polaridad clara. Esta adaptación mejora la precisión del modelo al evitar forzar clasificaciones binarias en textos ambiguos.

---

## 🚀 Inicio Rápido

### 1. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 2. Ejecutar el notebook para entrenar el modelo
```bash
jupyter notebook sentimeltal_api.ipynb
# Ejecutar todas las celdas para generar el modelo
```

### 3. Iniciar la API
```bash
cd api
uvicorn main:app --reload --port 8000
```

### 4. Probar la API
```bash
# Health check
curl http://localhost:8000/health

# Análisis de sentimiento
curl -X POST "http://localhost:8000/sentiment" \
     -H "Content-Type: application/json" \
     -d '{"text": "¡Me encanta este producto!"}'
```

### 5. Documentación interactiva
Abrir en el navegador: **http://localhost:8000/docs**

---

## 🏗️ Arquitectura General

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SentimentAPI                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────────────┐         ┌──────────────────────────────┐ │
│  │   📊 Data Science    │         │      🐍 API (FastAPI)        │ │
│  │     (Notebook)       │         │                              │ │
│  │                      │         │  • POST /sentiment           │ │
│  │  • EDA               │  ────►  │  • GET /health               │ │
│  │  • Preprocesamiento  │         │  • GET /stats                │ │
│  │  • TF-IDF            │         │  • Validación JSON           │ │
│  │  • Logistic Regr.    │         │  • Swagger UI                │ │
│  │  • Serialización     │         │                              │ │
│  │                      │         │                              │ │
│  └──────────────────────┘         └──────────────────────────────┘ │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 1️⃣ Componente Data Science (Notebook)

| Aspecto | Descripción |
|---------|-------------|
| **Objetivo** | Entrenar un modelo de clasificación de sentimientos |
| **Dataset** | Feedbacks en español (traducción automática desde inglés) |
| **Output** | Modelo serializado para producción |
| **Tecnologías** | Python, Pandas, Scikit-learn, NLTK, Deep Translator |

### 2️⃣ Componente Back-end (API)

| Aspecto | Descripción |
|---------|-------------|
| **Framework** | Python / FastAPI |
| **Endpoints** | `/sentiment`, `/health`, `/stats` |
| **Función** | Validar input, consumir modelo ML, devolver respuesta JSON |
| **Documentación** | Swagger UI automática en `/docs` |

---

## 📁 Estructura del Proyecto

```
📦 SentimentAPI/
├── 📓 sentimeltal_api.ipynb      # Notebook completo (EDA + Modelo + API)
├── 📊 sentiment-analysis.csv      # Dataset original (inglés)
├── 📊 sentiment-analysis-ES.csv   # Dataset traducido (español)
├── 📄 README.md                   # Documentación
├── 📄 requirements.txt            # Dependencias Python
├── 📁 api/
│   └── main.py                    # API FastAPI
└── 📁 models/
    ├── tfidf_vectorizer.joblib    # Vectorizador TF-IDF
    ├── sentiment_model.joblib     # Modelo entrenado
    ├── model_config.joblib        # Configuración del modelo
    └── preprocess_config.joblib   # Config. preprocesamiento
```

---

## 🔌 API Endpoints

### POST /sentiment
Analiza el sentimiento de un texto.

**Request:**
```json
{
  "text": "¡Me encanta este producto! Es increíble."
}
```

**Response:**
```json
{
  "prevision": "Positive",
  "probabilidad": 0.92
}
```

### GET /health
Verifica el estado de la API.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### GET /stats
Obtiene estadísticas de uso.

**Response:**
```json
{
  "total_requests": 150,
  "positive_count": 95,
  "negative_count": 55,
  "positive_percentage": 63.33
}
```

---

## 📓 Notebook: Pipeline Completo

El notebook `sentimeltal_api.ipynb` está organizado en **6 secciones principales**:

### 📊 Sección 1: Exploración de Datos (EDA)
- Carga y análisis del dataset original
- Estadísticas descriptivas
- Detección de valores nulos y duplicados
- Análisis de sentimientos, fuentes y ubicaciones
- Análisis de texto
- Visualizaciones (barras, pie, histogramas, boxplots)

### 🌐 Sección 2: Traducción al Español
- Función de traducción con `deep-translator`
- Traducción batch con barra de progreso
- Generación de `sentiment-analysis-ES.csv`

### 🔧 Sección 3: Preprocesamiento de Texto
- Normalización (minúsculas, sin URLs/menciones/hashtags)
- Eliminación de stopwords en español
- Stemming con `SnowballStemmer`

### 🔢 Sección 4: Vectorización y Entrenamiento
- División train/test estratificada (80/20)
- Vectorización TF-IDF (5000 features, n-gramas)
- Entrenamiento de Logistic Regression
- Evaluación: Accuracy, Precision, Recall, F1-Score
- Matriz de confusión

### 💾 Sección 5: Serialización
- Exportación con joblib
- Función de predicción completa
- Pruebas de predicción con ejemplos

### 🌐 Sección 6: API REST
- Generación del archivo `api/main.py`
- Instrucciones de ejecución

---

## 🛠️ Tecnologías Utilizadas

### Data Science (Notebook)
| Tecnología | Uso |
|------------|-----|
| 🐍 Python 3.10+ | Lenguaje principal |
| 📊 Pandas, NumPy | Manipulación de datos |
| 📈 Matplotlib, Seaborn | Visualizaciones |
| 🤖 scikit-learn | Modelo ML (TF-IDF + LogReg) |
| 📝 NLTK | Preprocesamiento (stopwords, stemming) |
| 🌐 Deep Translator | Traducción al español |
| 💾 joblib | Serialización del modelo |

### API (Producción)
| Tecnología | Uso |
|------------|-----|
| ⚡ FastAPI | Framework web REST |
| 📝 Pydantic | Validación de datos |
| 🔄 Uvicorn | Servidor ASGI |

---

## 📊 Ejemplos de Uso

### Python
```python
import requests

response = requests.post(
    "http://localhost:8000/sentiment",
    json={"text": "¡Me encanta este producto!"}
)
print(response.json())
# {"prevision": "Positive", "probabilidad": 0.92}
```

### cURL
```bash
curl -X POST "http://localhost:8000/sentiment" \
     -H "Content-Type: application/json" \
     -d '{"text": "El servicio fue terrible"}'
```

### JavaScript (fetch)
```javascript
const response = await fetch('http://localhost:8000/sentiment', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text: '¡Excelente atención!'})
});
const data = await response.json();
console.log(data.prevision); // "Positive"
```

---

## 🎯 Casos de Uso

| Área | Aplicación |
|------|------------|
| 📞 **Atención al Cliente** | Clasificación automática de tickets y priorización |
| 📈 **Marketing** | Análisis de campañas y percepción de marca |
| 📊 **Monitoreo** | Dashboard de sentimientos en tiempo real |
| 🛒 **E-commerce** | Análisis de reseñas de productos |
| 📱 **Redes Sociales** | Monitoreo de menciones y tweets |

---

## 🚀 Despliegue

### Local
```bash
# Instalar dependencias
pip install -r requirements.txt

# Ejecutar notebook para entrenar modelo
jupyter notebook sentimeltal_api.ipynb

# Ejecutar API
cd api
uvicorn main:app --reload --port 8000
```

### Docker (Opcional)
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

---

## ✅ Funcionalidades MVP Implementadas

- [x] Notebook completo con EDA, preprocesamiento y entrenamiento
- [x] Traducción automática de textos al español
- [x] Modelo de clasificación (TF-IDF + Logistic Regression)
- [x] Endpoint POST /sentiment con clasificación y probabilidad
- [x] Modelo entrenado y cargable (joblib)
- [x] Validación de input (texto no vacío, longitud mínima)
- [x] Respuesta clara con label y probabilidad
- [x] Endpoint GET /health para monitoreo
- [x] Endpoint GET /stats para estadísticas
- [x] Documentación Swagger automática

## 🔮 Funcionalidades Opcionales (Para Extender)

- [ ] Persistencia en base de datos (PostgreSQL)
- [ ] Interfaz web con Streamlit
- [ ] Batch processing para CSV
- [ ] Explicabilidad (top features)
- [ ] Contenerización completa con docker-compose
- [ ] Tests automatizados con pytest

---

## 👥 Equipo

Proyecto desarrollado por **"No Data - No Code"** en el marco del Hackatón **No Country** 🌎

## 📄 Licencia

Este proyecto está bajo licencia MIT.

---

<p align="center">
  <i>💡 Transformando feedback en insights accionables</i>
</p>
