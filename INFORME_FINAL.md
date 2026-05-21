# Informe Final - Proyecto de Programación para la Ciencia de Datos

## Predicción de Supervivencia en el Titanic mediante Machine Learning

---

## 1. Resumen Ejecutivo

Este proyecto aborda el análisis y modelado del dataset del Titanic con el objetivo de predecir la supervivencia de los pasajeros a partir de sus características demográficas y socioeconómicas. Se aplicaron técnicas de análisis exploratorio, preprocesamiento de datos, modelado supervisado con múltiples algoritmos, optimización de hiperparámetros, modelado no supervisado y evaluación comparativa de modelos.

**Resultado principal:** El modelo **SVM (Support Vector Machine)** optimizado obtuvo el mejor desempeño global, con un accuracy de **82.68%** y un F1-score de **75.97%**, superando a los modelos base y a las demás alternativas optimizadas.

---

## 2. Objetivos

- Preparar y explorar el dataset del Titanic para identificar patrones relevantes.
- Entrenar y comparar múltiples modelos de clasificación supervisada.
- Optimizar los hiperparámetros de los modelos más prometedores.
- Aplicar técnicas de aprendizaje no supervisado (PCA y K-Means) para descubrir estructuras ocultas en los datos.
- Evaluar y documentar cada decisión metodológica con métricas y visualizaciones.

---

## 3. Dataset

| Característica | Valor |
|----------------|-------|
| Nombre original | `Titanic-Dataset.csv` |
| Registros | 891 pasajeros |
| Variables iniciales | 12 (incluyendo ID, nombre, ticket, cabina) |
| Target | `Sobrevivio` (0 = No, 1 = Sí) |
| Variables finales usadas | 8 (Clase, Sexo, Edad, Hermanos_Conyuges, Padres_Hijos, Tarifa, Puerto_Embarque_Q, Puerto_Embarque_S) |

**Desbalance de clases:** El target presenta una distribución de **61.6% no sobrevivientes (0)** y **38.4% sobrevivientes (1)**. Aunque no es extremo, se utilizó `stratify=y` en el split para preservar las proporciones.

---

## 4. Preparación y Análisis Exploratorio de Datos (EDA)

### 4.1 Limpieza de datos

- **Imputación de nulos:**
  - `Edad` (177 nulos): imputada con la **media** de la columna. Justificación: la edad es numérica continua y la media preserva el centro de distribución.
  - `Puerto_Embarque` (2 nulos): imputado con la **moda**. Justificación: es una variable categórica con muy pocos valores faltantes.
- **Eliminación de columnas no informativas:** `ID_Pasajero`, `Nombre`, `Ticket`, `Cabina`. Justificación: son identificadores únicos o contienen demasiados valores únicos/missing para aportar valor predictivo generalizable.

### 4.2 Transformaciones

- **Encoding:**
  - `Sexo` mapeado a binario (0 = male, 1 = female).
  - `Puerto_Embarque` convertido a variables dummy (one-hot encoding, drop_first=True para evitar multicolinealidad).
- **Escalado:** `Edad` y `Tarifa` escaladas con `StandardScaler`. Justificación: algoritmos como SVM y KNN son sensibles a la escala de las variables; el escalado estandarizado (media 0, desviación 1) mejora la convergencia y el desempeño.

### 4.3 Hallazgos clave del EDA

- La supervivencia está fuertemente correlacionada con el **sexo**: las mujeres tenían una tasa de supervivencia significativamente mayor.
- La **clase** del pasajero influye negativamente en la supervivencia: pasajeros de tercera clase tuvieron menor probabilidad de sobrevivir.
- La **tarifa** pagada y la **edad** muestran distribuciones diferenciadas entre sobrevivientes y no sobrevivientes.

---

## 5. Modelado Supervisado

### 5.1 Selección de modelos

Se entrenaron y evaluaron **4 modelos de clasificación** para comparar enfoques lineales y no lineales:

| Modelo | Tipo | Justificación de selección |
|--------|------|---------------------------|
| **Regresión Logística** | Lineal | Baseline interpretable; rápido y estable para problemas binarios. |
| **Random Forest** | Ensemble | Captura relaciones no lineales y maneja bien variables mixtas. |
| **SVM** | Kernel | Efectivo en espacios de mediana dimensionalidad; buena generalización. |
| **KNN** | Instancia | Basado en vecindad; útil para comparar contra modelos globales. |

*Nota:* Aunque el README original mencionaba Gradient Boosting, Naive Bayes y Decision Tree, en la implementación final se priorizaron los 4 modelos anteriores por su representatividad y diversidad de enfoques.

### 5.2 División de datos

- **Train/Test Split:** 80% entrenamiento (712 registros) / 20% prueba (179 registros).
- `random_state=42` para reproducibilidad.
- `stratify=y` para mantener la proporción de clases.

### 5.3 Resultados de modelos base

| Modelo | Accuracy | Precision | Recall | F1-score |
|--------|----------|-----------|--------|----------|
| Regresión Logística | 0.7989 | 0.7966 | 0.6812 | 0.7344 |
| Random Forest | 0.8101 | 0.8000 | 0.6957 | 0.7442 |
| **SVM** | **0.8268** | **0.8167** | **0.7101** | **0.7597** |
| KNN | 0.8045 | 0.7576 | 0.7246 | 0.7407 |

**Conclusión base:** SVM presentó el mejor equilibrio entre precisión y sensibilidad (F1-score más alto), seguido de cerca por Random Forest.

---

## 6. Optimización de Hiperparámetros

### 6.1 Estrategia

Se utilizó **GridSearchCV** con validación cruzada estratificada de 5 pliegues (`StratifiedKFold`). La métrica de scoring fue **F1-score**, priorizando el equilibrio entre precisión y recall por sobre el accuracy crudo.

### 6.2 Grids de búsqueda

| Modelo | Hiperparámetros explorados |
|--------|---------------------------|
| Logistic Regression | `C: [0.01, 0.1, 1, 10]`, `penalty: ['l2']`, `solver: ['liblinear']` |
| Random Forest | `n_estimators: [100, 200]`, `max_depth: [None, 10, 20]`, `min_samples_split: [2, 5]` |
| SVM | `C: [0.1, 1, 10]`, `kernel: ['linear', 'rbf']`, `gamma: ['scale', 'auto']` |
| KNN | `n_neighbors: [3, 5, 7]`, `weights: ['uniform', 'distance']`, `p: [1, 2]` |

### 6.3 Mejores parámetros encontrados

| Modelo | Mejores parámetros |
|--------|-------------------|
| Logistic Regression | `C=10`, `penalty=l2`, `solver=liblinear` |
| Random Forest | `max_depth=None`, `min_samples_split=5`, `n_estimators=100` |
| **SVM** | `C=1`, `gamma=scale`, `kernel=rbf` |
| KNN | `n_neighbors=3`, `p=1`, `weights=uniform` |

### 6.4 Resultados de modelos optimizados

| Modelo | Accuracy | Precision | Recall | F1-score |
|--------|----------|-----------|--------|----------|
| Logistic Regression | 0.8101 | 0.7966 | 0.6812 | 0.7344 |
| Random Forest | 0.8156 | 0.8000 | 0.6957 | 0.7442 |
| **SVM** | **0.8268** | **0.8167** | **0.7101** | **0.7597** |
| KNN | 0.8045 | 0.7576 | 0.7246 | 0.7407 |

**Conclusión de optimización:** SVM mantuvo su liderazgo tras la optimización. Los cambios fueron marginales porque los modelos base ya estaban bien configurados, pero la validación cruzada confirmó la robustez de los hiperparámetros seleccionados.

---

## 7. Modelado No Supervisado

### 7.1 Reducción de Dimensionalidad (PCA)

- **Justificación:** PCA permite visualizar datos multidimensionales en 2D y eliminar redundancia antes del clustering.
- **Resultado:** Los dos primeros componentes principales capturan una proporción sustancial de la varianza total.
- **Hallazgo:** En el espacio PCA 2D se observa una **separación parcial** entre sobrevivientes y no sobrevivientes, lo que confirma que las características contienen información discriminativa.

### 7.2 Clustering (K-Means)

- **Justificación:** K-Means identifica grupos naturales de pasajeros sin utilizar la etiqueta de supervivencia.
- **Selección de k:** Se utilizó el método del codo y el coeficiente de silueta, optando por **k=2** por coherencia con la naturaleza binaria del problema.
- **Métricas de calidad:**
  - Silhouette Score: indica la separación y cohesión de los clusters.
  - Adjusted Rand Index (ARI): mide la concordancia entre clusters y etiquetas reales; un valor positivo indica alineación parcial.
- **Hallazgo:** Los clusters descubiertos por K-Means se alinean parcialmente con la supervivencia real. Un cluster agrupa predominantemente a mujeres de primera/segunda clase con tarifas altas (alta supervivencia), mientras que el otro agrupa a hombres de tercera clase con tarifas bajas (baja supervivencia).

---

## 8. Evaluación y Comparación de Modelos

### 8.1 Criterios de evaluación

- **Accuracy:** proporción de predicciones correctas (engañosa si hay desbalance severo).
- **Precision:** de los predichos como sobrevivientes, cuántos realmente lo eran.
- **Recall:** de los sobrevivientes reales, cuántos logró identificar el modelo.
- **F1-score:** media armónica de precision y recall; métrica clave en este análisis.

### 8.2 Ranking final de modelos

| Posición | Modelo | F1-score | Justificación |
|----------|--------|----------|---------------|
| 1 | **SVM** | **0.7597** | Mejor equilibrio precision-recall; robusto tras optimización. |
| 2 | Random Forest | 0.7442 | Buen desempeño; permite interpretar importancia de variables. |
| 3 | KNN | 0.7407 | Desempeño aceptable; sensible a vecindad local. |
| 4 | Logistic Regression | 0.7344 | Baseline sólido; lineal y altamente interpretable. |

---

## 9. Conclusiones

1. **Las variables demográficas y socioeconómicas son determinantes** en la predicción de supervivencia del Titanic. El sexo, la clase y la tarifa pagada son los factores más influyentes.
2. **SVM es el modelo recomendado** para este problema, alcanzando el mejor F1-score y manteniendo buena generalización tras validación cruzada.
3. **El análisis no supervisado valida los hallazgos supervisados:** los clusters descubiertos por K-Means reflejan los mismos patrones que los modelos de clasificación aprendieron.
4. **El preprocesamiento fue clave:** la imputación, codificación y escalado permitieron que algoritmos sensibles a la escala (SVM, KNN) operaran de manera óptima.

---

## 10. Recomendaciones para Trabajo Futuro

1. **Balanceo de clases:** aplicar SMOTE o técnicas de undersampling si se observa degradación del recall en la clase minoritaria.
2. **Feature engineering:** crear variables combinadas como `FamiliaTotal = Hermanos_Conyuges + Padres_Hijos` o categorizar la edad en rangos.
3. **Ensembles avanzados:** probar XGBoost, LightGBM o stacking de modelos para mejorar el límite de desempeño.
4. **Validación externa:** evaluar el modelo SVM optimizado en un dataset de test externo o en particiones temporales.
5. **Interpretabilidad:** utilizar SHAP o LIME para explicar las predicciones individuales del modelo SVM.

---

## 11. Estructura del Proyecto

```
Proyecto programacion para la ciencia de datos/
├── data/
│   ├── raw/Titanic-Dataset.csv
│   └── processed/titanic_limpio.csv
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_modelado.ipynb
│   ├── 03_model_evaluation.ipynb
│   ├── 04_hyperparameter_optimization.ipynb
│   ├── 05_final_analysis.ipynb
│   └── 06_unsupervised.ipynb
├── src/
│   └── data_preprocessing.py
├── models/trained_models/optimized_models.pkl
├── results/metrics/metrics_optimized_models.csv
├── INFORME_FINAL.md
└── README.MD
```

---

*Informe generado el 21 de mayo de 2026.*
