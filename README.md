# Sistema de Lógica Difusa para Rendimiento Académico

Sistema completo de lógica difusa tipo Mamdani combinado con clusterización Fuzzy C-Means (FCM) para evaluar el rendimiento académico de estudiantes.

## Características

- ✅ **Sistema de Lógica Difusa Mamdani**
  - Variables de entrada configurables (horas de estudio, asistencia, notas, etc.)
  - Variable de salida: Rendimiento Académico
  - Funciones de pertenencia triangulares y trapezoidales
  - Motor de inferencia completo
  - Desfuzzificación por método del centroide

- ✅ **Clusterización Fuzzy C-Means**
  - Análisis de clusters en el dataset
  - Visualización de centroides
  - Generación automática de reglas difusas desde clusters

- ✅ **Interfaz Interactiva**
  - Sliders para ajustar variables de entrada
  - Panel de edición de funciones de pertenencia
  - Editor de reglas difusas
  - Visualizaciones interactivas con Plotly
  - Indicador visual del rendimiento académico

## Instalación

1. Instala las dependencias:
```bash
pip install -r requirements.txt
```

## Uso

1. Asegúrate de que el archivo `bd_students_per_v2.csv` esté en el directorio raíz.

2. Ejecuta la aplicación:
```bash
streamlit run app.py
```

3. La aplicación se abrirá en tu navegador (normalmente en `http://localhost:8501`).

## Estructura del Proyecto

```
.
├── app.py                      # Interfaz principal con Streamlit
├── fuzzy_system.py             # Sistema de lógica difusa Mamdani
├── membership_functions.py     # Funciones de pertenencia
├── fcm_clustering.py           # Clusterización Fuzzy C-Means
├── requirements.txt            # Dependencias
├── README.md                   # Este archivo
└── bd_students_per_v2.csv     # Dataset
```

## Módulos

### `membership_functions.py`
Contiene las clases para funciones de pertenencia:
- `TriangularMF`: Función de pertenencia triangular
- `TrapezoidalMF`: Función de pertenencia trapezoidal
- `create_default_membership_functions()`: Crea funciones por defecto

### `fuzzy_system.py`
Implementa el sistema de lógica difusa:
- `FuzzyVariable`: Variable difusa con funciones de pertenencia
- `FuzzyRule`: Regla IF-THEN
- `MamdaniFuzzySystem`: Sistema completo con inferencia y desfuzzificación

### `fcm_clustering.py`
Implementa Fuzzy C-Means:
- `FuzzyCMeans`: Clase principal para clusterización
- Métodos para visualización y extracción de reglas

### `app.py`
Interfaz principal con Streamlit que integra todos los módulos.

## Funcionalidades de la Interfaz

### Tab 1: Sistema Difuso
- Sliders para ajustar valores de entrada
- Cálculo del rendimiento académico
- Visualización de la salida difusa y valor desfuzzificado
- Indicador visual del rendimiento

### Tab 2: Funciones de Pertenencia
- Visualización de todas las funciones de pertenencia
- Editor para modificar parámetros (triangulares y trapezoidales)
- Gráficos interactivos

### Tab 3: Reglas Difusas
- Lista de reglas actuales
- Editor para añadir nuevas reglas
- Importación de reglas desde clusterización FCM
- Eliminación de reglas

### Tab 4: Clusterización
- Estadísticas de clusters
- Tabla de centroides
- Visualización 2D de clusters
- Distribución de datos por cluster

### Tab 5: Visualizaciones
- Estadísticas descriptivas del dataset
- Distribución del rendimiento
- Matriz de correlación
- Scatter plots interactivos

## Variables del Sistema

### Variables de Entrada (configurables)
- **studytime**: Horas de estudio (0-10)
- **attendance**: Asistencia en porcentaje (0-100)
- **english**: Nota de Inglés (0-100)
- **math**: Nota de Matemáticas (0-100)
- **science**: Nota de Ciencias (0-100)
- **social_science**: Nota de Ciencias Sociales (0-100)
- **art_culture**: Nota de Arte/Cultura (0-100)
- **age**: Edad
- **family_size**: Tamaño de la familia

### Variable de Salida
- **rendimiento**: Rendimiento Académico (0-100)
  - Conjuntos difusos: Muy_Bajo, Bajo, Medio, Alto, Muy_Alto

## Notas

- El rendimiento académico se calcula como el promedio de las notas (english, math, science, social_science, art_culture).
- Las funciones de pertenencia por defecto se generan automáticamente dividiendo el rango en conjuntos difusos.
- Puedes ajustar manualmente todos los parámetros de las funciones de pertenencia.
- Las reglas generadas desde FCM pueden ser importadas al sistema difuso.

## Autor

Sistema desarrollado para análisis de rendimiento académico usando lógica difusa y clusterización.

