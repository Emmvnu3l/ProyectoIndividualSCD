# Proyecto de Machine Learning - Predicción de Supervivencia en el Titanic

Proyecto de Programación para la Ciencia de Datos que aplica técnicas de análisis exploratorio, modelado supervisado y no supervisado sobre el dataset del Titanic para predecir la supervivencia de los pasajeros.

## Estructura del Proyecto

```
Proyecto programacion para la ciencia de datos/
├── data/
│   ├── raw/                    # Dataset original
│   │   └── Titanic-Dataset.csv
│   └── processed/              # Datos procesados
│       └── titanic_limpio.csv
├── notebooks/                  # Notebooks Jupyter
│   ├── 01_exploratory_analysis.ipynb      # Análisis exploratorio y preprocesamiento
│   ├── 02_modelado.ipynb                  # Modelado supervisado base
│   ├── 03_model_evaluation.ipynb          # Evaluación comparativa de modelos
│   ├── 04_hyperparameter_optimization.ipynb # Optimización de hiperparámetros
│   ├── 05_final_analysis.ipynb              # Análisis final y conclusiones
│   └── 06_unsupervised.ipynb                # Modelado no supervisado (PCA + K-Means)
├── src/                        # Módulos Python reutilizables
│   └── data_preprocessing.py   # Preprocesamiento
├── models/                     # Modelos entrenados
│   └── trained_models/         # Modelos serializados (.pkl)
├── results/                    # Resultados
│   ├── metrics/               # Métricas CSV
│   └── plots/                 # Visualizaciones
├── INFORME_FINAL.md           # Informe final del proyecto
└── README.MD                  # Este archivo
```

## Requisitos

- Python 3.8 o superior

## Configuración del Entorno Virtual

Sigue estos pasos para configurar el entorno virtual y usarlo en todo el proyecto:

### 1. Crear el Entorno Virtual

Abre una terminal en la carpeta raíz del proyecto (`pplcdd/`) y ejecuta:

**Windows:**
```bash
python -m venv venv
```

**Linux/Mac:**
```bash
python3 -m venv venv
```

Esto creará una carpeta `venv/` con el entorno virtual aislado.

### 2. Activar el Entorno Virtual

**Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

Verás que el prompt cambia a algo como: `(venv) C:\Users\...\{nombreProyecto}>`

### 3. Instalar Dependencias

Con el entorno activado, instala todas las dependencias:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter ipykernel plotly
```
o con requeriment .txt
`pip install -r requirements.txt`

### 4. Configurar VS Code para usar el Entorno

Para que VS Code use el entorno virtual en todos los archivos:

1. Abre la paleta de comandos (`Ctrl+Shift+P`)
2. Escribe y selecciona: `Python: Select Interpreter`
3. Selecciona la ruta que apunta a `venv\Scripts\python.exe`

O presiona `Ctrl+Shift+P` → `Preferences: Open Settings (JSON)` y añade:

```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}/venv/Scripts/python.exe"
}
```

### 5. Verificar la Configuración

Crea un archivo de prueba o abre un notebook y ejecuta:

```python
import sys
print(sys.executable)
```

Debe mostrar la ruta al Python del entorno virtual, por ejemplo:
`C:\Users\...\pplcdd\venv\Scripts\python.exe`

### 6. Desactivar el Entorno

Cuando termines de trabajar:

```bash
deactivate
```

### Tips Importantes

- **Siempre activa el entorno** antes de ejecutar notebooks o scripts
- Si instalas nuevas librerías, hazlo con el entorno activado
- El entorno aísla las dependencias del proyecto del sistema global

## Uso

### Ejecución Secuencial

Los notebooks deben ejecutarse en orden:

1. **`01_exploratory_analysis.ipynb`**
   - Carga y análisis exploratorio del dataset Titanic
   - Visualizaciones descriptivas (distribuciones, supervivencia por categoría)
   - Limpieza: imputación de nulos, eliminación de columnas no informativas
   - Preprocesamiento: encoding categórico y escalado numérico
   - Guarda datos procesados en `data/processed/titanic_limpio.csv`

2. **`02_modelado.ipynb`**
   - Entrenamiento de 4 modelos de clasificación supervisada
   - Regresión Logística, Random Forest, SVM, KNN
   - Evaluación base con accuracy, precision, recall, F1-score

3. **`03_model_evaluation.ipynb`**
   - Evaluación comparativa formal de los modelos base
   - Matrices de confusión y classification reports
   - Visualización interactiva de métricas con Plotly

4. **`04_hyperparameter_optimization.ipynb`**
   - Optimización con GridSearchCV y validación cruzada estratificada (5 folds)
   - Scoring por F1-score para equilibrar precision y recall
   - Guarda modelos optimizados en `models/trained_models/optimized_models.pkl`

5. **`05_final_analysis.ipynb`**
   - Integración de resultados optimizados
   - Comparación visual final y ejemplo de predicción
   - Conclusiones y trabajo futuro

6. **`06_unsupervised.ipynb`**
   - Reducción de dimensionalidad con PCA
   - Clustering con K-Means (método del codo y silhouette)
   - Comparación de clusters vs etiqueta real de supervivencia

### Uso de Módulos

Los módulos en `src/` pueden importarse en cualquier notebook:

```python
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.getcwd()), 'src'))

from data_preprocessing import (
    plot_categorical_distribution,
    plot_numerical_distribution,
    plot_survival_by_category,
    summarize_nulls,
    translate_columns,
    imputar_nulos,
    eliminar_columnas_inutiles,
    encoding,
    scaling
)
```

## Dataset

- **Nombre**: `Titanic-Dataset.csv`
- **Registros**: 891 pasajeros
- **Variables iniciales**: 12 (incluyendo ID, nombre, ticket, cabina)
- **Variables finales**: 8 (tras limpieza y preprocesamiento)
- **Target**: Variable binaria `Sobrevivio` (0: No sobrevivió, 1: Sobrevivió)

### Variables Principales

**Demográficas:**
- `Edad`: Edad del pasajero en años (escalada con StandardScaler)
- `Sexo`: Género (0 = male, 1 = female)

**Socioeconómicas:**
- `Clase`: Clase del pasajero (1, 2, 3)
- `Tarifa`: Precio del boleto pagado (escalada con StandardScaler)

**Familiar:**
- `Hermanos_Conyuges`: Número de hermanos/cónyuges a bordo
- `Padres_Hijos`: Número de padres/hijos a bordo

**Embarque:**
- `Puerto_Embarque_Q`: Dummy para embarque en Queenstown
- `Puerto_Embarque_S`: Dummy para embarque en Southampton

## Modelos Implementados

### Supervisados
1. **Logistic Regression** — Baseline lineal interpretable
2. **Random Forest** — Ensemble de árboles para capturar no linealidades
3. **SVM** (Support Vector Machine) — Kernel RBF para buena generalización
4. **K-Nearest Neighbors** — Clasificación basada en vecindad local

### No Supervisados
5. **PCA** (Principal Component Analysis) — Reducción de dimensionalidad y visualización 2D
6. **K-Means** — Clustering para descubrir grupos naturales de pasajeros

## Métricas de Evaluación

| Métrica | Descripción | Por qué se usa |
|---------|-------------|----------------|
| **Accuracy** | Proporción de predicciones correctas | Referencia general de desempeño |
| **Precision** | De los predichos como sobrevivientes, cuántos realmente lo eran | Evita falsos positivos |
| **Recall** | De los sobrevivientes reales, cuántos identificó el modelo | Evita falsos negativos |
| **F1-Score** | Media armónica de precision y recall | **Métrica principal** por equilibrio |
| **Silhouette Score** | Calidad del clustering (cohesión y separación) | Para K-Means |
| **Adjusted Rand Index (ARI)** | Concordancia entre clusters y etiquetas reales | Para validar clustering |

## Consideraciones Importantes

⚠️ **Desbalance moderado del Target**: El dataset presenta una distribución de aproximadamente **61.6% no sobrevivientes (0)** y **38.4% sobrevivientes (1)**. Aunque no es extremo, se utilizó `stratify=y` en el train/test split y se priorizó el **F1-score** como métrica de scoring en GridSearchCV para mantener el equilibrio entre precision y recall.

⚠️ **Sensibilidad al escalado**: SVM y KNN son sensibles a la escala de las variables. El uso de `StandardScaler` sobre `Edad` y `Tarifa` fue una decisión crítica para garantizar el desempeño óptimo de estos modelos.

⚠️ **Reproducibilidad**: Todos los notebooks usan `random_state=42` y la semilla se propaga a los modelos y a la validación cruzada para garantizar resultados reproducibles.

## Resultados

Los resultados se guardan en:
- **Métricas**: `results/metrics/*.csv`
- **Visualizaciones**: `results/plots/*.png`
- **Modelos**: `models/trained_models/*.pkl`

## Recomendaciones para Trabajo Futuro

1. **Balanceo de clases**: aplicar SMOTE o técnicas de undersampling para mejorar el recall en la clase minoritaria (sobrevivientes).
2. **Feature engineering**: crear variables combinadas como `FamiliaTotal = Hermanos_Conyuges + Padres_Hijos` o categorizar la edad en rangos.
3. **Ensembles avanzados**: probar XGBoost, LightGBM o stacking de modelos para superar el límite de desempeño actual (~83% accuracy).
4. **Validación externa**: evaluar el modelo SVM optimizado en un dataset de test externo o en particiones temporales.
5. **Interpretabilidad**: utilizar SHAP o LIME para explicar las predicciones individuales del modelo SVM y entender qué variables impulsan cada decisión.
6. **Alternativas no supervisadas**: aplicar t-SNE para visualización no lineal y comparar con PCA; probar DBSCAN o Agglomerative Clustering como alternativas a K-Means.

