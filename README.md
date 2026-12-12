# Análisis de sentimiento en reseñas de películas (IMDB)

Autor: Cesar X. Diaz

## Descripción

Proyecto de **Procesamiento de Lenguaje Natural (PLN)**: un modelo que lee una reseña de película en inglés y predice si es **positiva** o **negativa**. Se usa el conjunto de datos de IMDB (50,000 reseñas: 25,000 positivas y 25,000 negativas).

Todo el trabajo está en el notebook [`1_analisis_sentimiento.ipynb`](./1_analisis_sentimiento.ipynb), que ya está guardado con sus resultados:

1. **Exploración** de los datos.
2. **Limpieza** del texto: se quitan las etiquetas HTML (`<br />`) con BeautifulSoup y los caracteres raros con expresiones regulares.
3. **Preparación:** 5,000 reseñas positivas y 5,000 negativas, divididas en 6,700 para entrenar y 3,300 para probar.
4. **De texto a números** con `TfidfVectorizer(stop_words='english')`: una matriz dispersa de 6,700 reseñas por 44,007 palabras.
5. **Entrenamiento** de una máquina de vectores de soporte (`SVC(kernel='linear')`) y pruebas con frases nuevas.
6. **Evaluación:** accuracy, F1 por clase, reporte de clasificación y matriz de confusión.
7. **Comparación** con regresión logística, Naive Bayes (gaussiano y multinomial) y árbol de decisión.
8. **Palabras con más peso** hacia positivo y hacia negativo.

## Estructura

```text
procesamiento_ln/
├── data/
│   └── IMDB Dataset.csv            # 50,000 reseñas de IMDB
├── 1_analisis_sentimiento.ipynb    # Notebook con todo el flujo y sus resultados
├── requirements.txt                # Dependencias
├── sentiment.png
├── LICENSE
└── README.md
```

## Instalación

Se necesita Python 3.10 o más reciente.

```bash
git clone https://github.com/cdiaznomina-bot/procesamiento_ln.git
cd procesamiento_ln

# Crear y activar el entorno virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac / Linux

# Instalar las dependencias
pip install -r requirements.txt
```

Para correr el notebook:

```bash
jupyter lab
```

Abre `1_analisis_sentimiento.ipynb` y ejecuta las celdas en orden. Tarda unos minutos (la limpieza de las 50,000 reseñas y el entrenamiento del SVM son los pasos más lentos).

## Resultados

El SVM lineal clasifica bien el **87.6%** de las reseñas de prueba, con un F1 de 0.88 para las positivas y 0.87 para las negativas.

### Tabla de modelos

| Modelo | Accuracy |
|---|---|
| SVC (lineal) | 0.876 |
| Regresión logística | 0.876 |
| MultinomialNB | 0.857 |
| GaussianNB (3,000 palabras) | 0.802 |
| Árbol de decisión | 0.704 |

- Los modelos lineales (SVM y regresión logística) son los mejores con texto.
- `GaussianNB` necesita una matriz densa, así que para ese modelo se usó un TF-IDF limitado a las 3,000 palabras más frecuentes para no llenar la memoria.
- El árbol de decisión es el peor: con decenas de miles de columnas se sobreajusta.

### Palabras con más peso

- **Hacia positivo:** great, excellent, best, wonderful, perfect, loved, highly, love, brilliant, favorite.
- **Hacia negativo:** worst, awful, bad, waste, boring, supposed, disappointing, poor, dull, stupid.

### Limitación: la negación

El modelo clasifica "The movie was not bad at all" como negativa. TF-IDF solo cuenta palabras sin importar el orden y, además, "not" se elimina por ser una *stop word*: al modelo solo le llegan `movie` y `bad`. Para mejorarlo se pueden usar n-gramas ("not bad" como un solo término) o modelos que sí leen el orden de las palabras.

## Licencia

MIT. Ver [LICENSE](./LICENSE).
