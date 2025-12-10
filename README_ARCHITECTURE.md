# 📚 Arquitectura del Sistema Híbrido FCM + Mamdani

## 🎯 Descripción General

Este sistema implementa un **pipeline automático híbrido** que combina:

1. **Fuzzy C-Means (FCM)**: Algoritmo de clustering difuso para descubrimiento de patrones
2. **Mamdani Fuzzy Inference**: Sistema de inferencia difusa para razonamiento y predicción

El sistema es **100% automático** - no requiere configuración manual de reglas ni funciones de pertenencia.

---

## 🔄 Pipeline Automático

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FLUJO COMPLETO DEL SISTEMA                   │
└─────────────────────────────────────────────────────────────────────┘

   1️⃣ CSV                2️⃣ FCM              3️⃣ Membership      4️⃣ Rules
  (Datos Reales)       (Clustering)        (Generación)      (Extracción)
       │                    │                   │                 │
       ↓                    ↓                   ↓                 ↓
  ┌──────────┐        ┌──────────┐        ┌──────────┐      ┌──────────┐
  │  Cargar  │───────▶│  Agrupar │───────▶│ Convertir│─────▶│  Crear   │
  │   Data   │        │Estudiantes│       │ Clusters │      │  Reglas  │
  │          │        │  en 3-5  │       │    a     │      │ IF-THEN  │
  │  + Calc  │        │ Clusters │       │ Funciones│      │          │
  │Rendimiento│        │  Difusos │       │  Difusas │      │          │
  └──────────┘        └──────────┘        └──────────┘      └──────────┘
                                                                  │
                                                                  ↓
                         5️⃣ Mamdani          ◀───────────────────┘
                        (Inferencia)
                             │
                             ↓
                     ┌──────────────┐
                     │ Predicción   │
                     │  Final del   │
                     │ Rendimiento  │
                     └──────────────┘
```

---

## 📂 Estructura de Archivos Modular

```
proyecto/
│
├── data_loader.py           # Módulo 1: Carga de datos
├── fcm.py                   # Módulo 2: Clustering FCM
├── membership.py            # Módulo 3: Funciones de pertenencia
├── rule_generator.py        # Módulo 4: Extracción de reglas
├── mamdani_system.py        # Módulo 5: Motor de inferencia
├── ui.py                    # Módulo 6: Componentes de interfaz
├── app_hybrid.py            # Aplicación principal (NUEVA)
│
├── bd_students_per_v2.csv   # Dataset de estudiantes
├── README_ARCHITECTURE.md   # Este archivo
└── requirements.txt         # Dependencias
```

---

## 🔍 Descripción Detallada de Cada Módulo

### 1️⃣ `data_loader.py` - Carga de Datos

**Propósito:** Cargar y preparar datos del CSV para el pipeline.

**Decisiones de IA:**
- ✅ Cálculo automático de `rendimiento` = promedio de 5 materias
- ✅ Detección de valores faltantes
- ✅ Normalización de rangos
- ✅ Selección automática de features relevantes

**Clase Principal:** `DataLoader`

**Métodos Clave:**
- `load_data()`: Carga CSV y calcula rendimiento
- `get_features_for_clustering()`: Prepara features para FCM
- `get_data_statistics()`: Retorna estadísticas del dataset

**Entrada:** `bd_students_per_v2.csv`

**Salida:**
```python
{
    'data': numpy array (N × M),
    'feature_names': ['studytime', 'attendance', 'english', 'math', 'science'],
    'rendimiento': pandas Series
}
```

---

### 2️⃣ `fcm.py` - Fuzzy C-Means Clustering

**Propósito:** Descubrir automáticamente grupos de estudiantes con características similares.

**Algoritmo FCM:**

```python
# Inicialización
U = matriz_aleatoria(N, C)  # N muestras, C clusters
U = normalizar(U)  # Cada fila suma 1

# Iteración hasta convergencia
while cambio > ε:
    # 1. Calcular centroides
    U_m = U ** m
    centroids = (U_m.T @ X) / sum(U_m, axis=0)

    # 2. Calcular distancias
    D[i,j] = ||x[i] - centroid[j]||

    # 3. Actualizar pertenencias
    U[i,j] = 1 / Σ_k (D[i,j] / D[i,k])^(2/(m-1))
```

**Parámetros:**
- `n_clusters`: Número de clusters (típicamente 3: Bajo, Medio, Alto)
- `m`: Parámetro de fuzzificación (2.0 recomendado)
- `max_iter`: Máximo de iteraciones (150)
- `error`: Umbral de convergencia (1e-6)

**Clase Principal:** `FuzzyCMeansClusterer`

**Métodos Clave:**
- `fit(data, feature_names)`: Entrena el modelo FCM
- `get_centroids()`: Retorna centroides en escala original
- `get_cluster_labels()`: Etiquetas de cluster dominante
- `get_cluster_statistics()`: Estadísticas detalladas por cluster

**Entrada:** Array numpy (N × M) con features normalizados

**Salida:**
```python
{
    'centroids': array (C × M),
    'u': matriz_pertenencia (N × C),
    'cluster_stats': [{
        'cluster_id': 0,
        'size': 234,
        'percentage': 35.2,
        'centroid': [2.5, 65.3, 58.2, ...],
        'feature_stats': {
            'studytime': {'min': 0.5, 'max': 4.8, 'mean': 2.5, ...},
            ...
        }
    }, ...]
}
```

---

### 3️⃣ `membership.py` - Generación de Funciones de Pertenencia

**Propósito:** Convertir centroides numéricos de FCM en conjuntos difusos lingüísticos (Bajo, Medio, Alto).

**Innovación Clave:**
- ❌ NO usa rangos arbitrarios (0-33, 33-66, 66-100)
- ✅ Rangos aprendidos de datos reales

**Proceso:**

```python
# Ejemplo para studytime:
# Cluster Bajo: centroid = 2.5
# Cluster Medio: centroid = 5.8
# Cluster Alto: centroid = 8.3

# Puntos de transición
punto_medio_bajo_medio = (2.5 + 5.8) / 2 = 4.15
punto_medio_medio_alto = (5.8 + 8.3) / 2 = 7.05

# Funciones generadas:
Bajo = Trapezoidal(0, 0, 2.5, 4.15)
Medio = Triangular(4.15, 5.8, 7.05)
Alto = Trapezoidal(7.05, 8.3, 10, 10)
```

**Tipos de Funciones:**

1. **Triangular**: `μ(x) = max(0, min((x-a)/(b-a), (c-x)/(c-b)))`
   - Parámetros: a (izquierda), b (pico), c (derecha)
   - Uso: Conjuntos intermedios (Medio)

2. **Trapezoidal**: `μ(x) = max(0, min((x-a)/(b-a), 1, (d-x)/(d-c)))`
   - Parámetros: a (izquierda), b (inicio meseta), c (fin meseta), d (derecha)
   - Uso: Extremos (Bajo, Alto) - captura mejor valores límite

**Clase Principal:** `MembershipFunctionGenerator`

**Métodos Clave:**
- `generate_from_fcm(fcm_model, target_range)`: Genera todas las funciones
- `_order_clusters_by_performance()`: Ordena clusters Bajo → Alto
- `_create_membership_functions_3sets()`: Crea funciones para 3 conjuntos
- `_create_output_variable()`: Crea variable rendimiento con 5 conjuntos

**Entrada:** Modelo FCM entrenado

**Salida:**
```python
{
    'studytime': FuzzyVariable(
        name='studytime',
        min_val=0,
        max_val=10,
        membership_functions={
            'Bajo': TrapezoidalMF(0, 0, 2.5, 4.15),
            'Medio': TriangularMF(4.15, 5.8, 7.05),
            'Alto': TrapezoidalMF(7.05, 8.3, 10, 10)
        }
    ),
    ...
    'rendimiento': FuzzyVariable(
        name='rendimiento',
        min_val=0,
        max_val=100,
        membership_functions={
            'Muy_Bajo': TrapezoidalMF(...),
            'Bajo': TriangularMF(...),
            'Medio': TriangularMF(...),
            'Alto': TriangularMF(...),
            'Muy_Alto': TrapezoidalMF(...)
        }
    )
}
```

---

### 4️⃣ `rule_generator.py` - Extracción de Reglas

**Propósito:** Generar reglas IF-THEN automáticamente desde los patrones descubiertos por FCM.

**Proceso de Extracción:**

```python
Para cada cluster:
    1. Obtener centroide del cluster
    2. Para cada feature del centroide:
        - Fuzzificar el valor
        - Determinar conjunto dominante (Bajo/Medio/Alto)
    3. Mapear cluster a nivel de rendimiento
    4. Crear regla IF-THEN
    5. Calcular peso desde tamaño del cluster
```

**Ejemplo de Regla Generada:**

```python
# Cluster 0 (35% de estudiantes):
# Centroid: [studytime=2.3, attendance=62.1, english=55.8, ...]

# Clasificación:
# studytime=2.3 → μ_Bajo=0.85, μ_Medio=0.15 → Bajo
# attendance=62.1 → μ_Bajo=0.12, μ_Medio=0.88 → Medio
# english=55.8 → μ_Bajo=0.73, μ_Medio=0.27 → Bajo

# Regla generada:
IF studytime=Bajo AND attendance=Medio AND english=Bajo
THEN rendimiento=Bajo (weight=0.65)
```

**Reglas Adicionales (Casos Extremos):**

```python
# Automáticamente añadidas:
1. IF ALL=Alto THEN rendimiento=Muy_Alto (weight=1.0)
2. IF ALL=Bajo THEN rendimiento=Muy_Bajo (weight=1.0)
3. IF ALL=Medio THEN rendimiento=Medio (weight=0.9)
```

**Clase Principal:** `RuleGenerator`

**Métodos Clave:**
- `generate_from_fcm()`: Genera todas las reglas
- `_classify_centroid_features()`: Clasifica cada feature del centroide
- `_map_clusters_to_output()`: Mapea clusters a conjuntos de salida
- `_generate_extreme_case_rules()`: Añade reglas de casos límite

**Entrada:** Modelo FCM + Variables difusas

**Salida:**
```python
[
    FuzzyRule(
        antecedents={'studytime': 'Bajo', 'attendance': 'Bajo', ...},
        consequent=('rendimiento', 'Muy_Bajo'),
        weight=0.65
    ),
    FuzzyRule(
        antecedents={'studytime': 'Medio', 'attendance': 'Medio', ...},
        consequent=('rendimiento', 'Medio'),
        weight=0.72
    ),
    ...
]
```

---

### 5️⃣ `mamdani_system.py` - Motor de Inferencia Mamdani

**Propósito:** Ejecutar razonamiento difuso para predecir rendimiento académico.

**Algoritmo de Inferencia Mamdani:**

```
Entrada crisp → [1] Fuzzificación → [2] Evaluación → [3] Implicación
                                                          ↓
                     Salida crisp ← [5] Desfuzzificación ← [4] Agregación
```

**Pasos Detallados:**

#### **[1] FUZZIFICACIÓN**

Convertir valores crisp a grados de pertenencia:

```python
studytime = 7.5

# Evaluar en cada función de pertenencia:
μ_Bajo(7.5) = 0.0
μ_Medio(7.5) = 0.25
μ_Alto(7.5) = 0.75

# Resultado:
studytime_fuzzy = {'Bajo': 0.0, 'Medio': 0.25, 'Alto': 0.75}
```

#### **[2] EVALUACIÓN DE REGLAS**

Para cada regla, calcular grado de activación usando **operador MIN (AND)**:

```python
Regla: IF studytime=Alto AND attendance=Alto AND english=Alto
       THEN rendimiento=Muy_Alto (weight=1.0)

# Grados de pertenencia:
μ_studytime_Alto = 0.75
μ_attendance_Alto = 0.85
μ_english_Alto = 0.68

# Activación:
α = MIN(0.75, 0.85, 0.68) × 1.0 = 0.68
```

#### **[3] IMPLICACIÓN**

Recortar función de consecuente a altura de activación:

```python
# Función original: Muy_Alto(x)
# Función recortada: min(Muy_Alto(x), 0.68)

Para cada punto x en [0, 100]:
    μ_recortada(x) = min(μ_Muy_Alto(x), 0.68)
```

#### **[4] AGREGACIÓN**

Combinar salidas de todas las reglas usando **operador MAX (OR)**:

```python
# Regla 1 genera: μ_1(x)
# Regla 2 genera: μ_2(x)
# Regla 3 genera: μ_3(x)

Para cada punto x:
    μ_agregada(x) = max(μ_1(x), μ_2(x), μ_3(x), ...)
```

#### **[5] DESFUZZIFICACIÓN (Método del Centroide)**

Convertir salida difusa a valor crisp:

```python
y* = Σ(y_i × μ(y_i)) / Σμ(y_i)

# Donde:
# y_i = valores del dominio [0, 1, 2, ..., 100]
# μ(y_i) = grado de pertenencia agregado en y_i

# Ejemplo:
# Si el área está centrada alrededor de 82:
y* = 82.35
```

**Clase Principal:** `MamdaniFuzzySystem`

**Métodos Clave:**
- `infer(crisp_inputs, output_var_name)`: Ejecuta inferencia completa
- `_evaluate_rule_antecedents()`: Evalúa reglas (operador MIN)
- `_defuzzify_centroid()`: Desfuzzificación por centroide
- `_classify_output()`: Clasifica resultado (Excelente/Bueno/Regular/Bajo)

**Entrada:**
```python
crisp_inputs = {
    'studytime': 7.5,
    'attendance': 85.0,
    'english': 80.0,
    'math': 75.0,
    'science': 78.0
}
```

**Salida:**
```python
{
    'crisp_output': 82.35,
    'fuzzy_output': array([0.0, 0.0, ..., 0.68, ..., 0.0]),
    'x_range': array([0, 0.1, 0.2, ..., 100]),
    'activated_rules': [
        {'rule': FuzzyRule(...), 'activation': 0.68, 'index': 2},
        {'rule': FuzzyRule(...), 'activation': 0.42, 'index': 5},
        ...
    ],
    'fuzzified_inputs': {
        'studytime': {'Bajo': 0.0, 'Medio': 0.25, 'Alto': 0.75},
        ...
    },
    'classification': 'Excelente 🟢'
}
```

---

### 6️⃣ `ui.py` - Componentes de Interfaz

**Propósito:** Funciones de visualización para explicar el funcionamiento del sistema.

**Funciones Principales:**

1. **`show_architecture_section()`**
   - Muestra diagrama del pipeline
   - Explica cada etapa detalladamente
   - Muestra ventajas del sistema híbrido

2. **`show_inference_explanation(inference_details, crisp_inputs)`**
   - Muestra valores fuzzificados con gráficos de barras
   - Lista reglas activadas
   - Visualiza salida difusa agregada
   - Explica cómo se llegó al resultado

3. **`show_cluster_visualization(fcm_model, feature_names)`**
   - Tabla de centroides
   - Gráficos 2D de clusters
   - Estadísticas por cluster

---

### 7️⃣ `app_hybrid.py` - Aplicación Principal

**Propósito:** Integrar todos los módulos en un pipeline automático con interfaz Streamlit.

**Estructura:**

```python
# 1. Configuración
st.set_page_config(...)

# 2. Estado de sesión
if 'system_initialized' not in st.session_state:
    # Inicializar variables de sesión

# 3. Sidebar - Configuración y botón de inicialización
with st.sidebar:
    if st.button("Inicializar Sistema"):
        # PIPELINE AUTOMÁTICO
        data_loader = DataLoader()
        fcm = FuzzyCMeansClusterer(...)
        mf_gen = MembershipFunctionGenerator()
        rule_gen = RuleGenerator()
        mamdani = MamdaniFuzzySystem()

        # Guardar en sesión

# 4. Tabs principales
if system_initialized:
    tab1: Predicción
    tab2: Arquitectura
    tab3: Clustering FCM
    tab4: Reglas
    tab5: Funciones de Pertenencia
```

**Flujo del Usuario:**

1. Usuario abre la aplicación
2. Ajusta parámetros (opcional)
3. Hace clic en "Inicializar Sistema Completo"
4. Sistema ejecuta pipeline automático (CSV → FCM → Membership → Rules → Mamdani)
5. Usuario navega entre tabs para:
   - Hacer predicciones
   - Ver arquitectura del sistema
   - Analizar clusters
   - Revisar reglas generadas
   - Visualizar funciones de pertenencia

---

## 🚀 Cómo Ejecutar

### Instalación

```bash
# Instalar dependencias
pip install -r requirements.txt
```

### Ejecución

```bash
# Ejecutar aplicación híbrida (NUEVA)
streamlit run app_hybrid.py
```

### Uso

1. La aplicación se abrirá en tu navegador
2. Haz clic en **"🚀 Inicializar Sistema Completo"** en el sidebar
3. Espera a que el pipeline se complete (5-10 segundos)
4. Navega entre las pestañas:
   - **🎯 Predicción**: Ajusta sliders y predice rendimiento
   - **📊 Arquitectura**: Lee cómo funciona el sistema
   - **🔬 Clustering**: Analiza los clusters descubiertos
   - **📝 Reglas**: Revisa las reglas generadas automáticamente
   - **📈 Funciones**: Visualiza funciones de pertenencia

---

## 🧠 Decisiones de IA en el Sistema

### 1. En `data_loader.py`
- ✅ Cálculo automático de rendimiento
- ✅ Selección automática de features relevantes
- ✅ Detección de valores faltantes

### 2. En `fcm.py`
- ✅ Agrupar estudiantes por patrones similares
- ✅ Determinar número óptimo de iteraciones (convergencia)
- ✅ Calcular pertenencias difusas (un estudiante puede pertenecer parcialmente a varios clusters)
- ✅ Identificar centroides representativos

### 3. En `membership.py`
- ✅ Determinar rangos de Bajo/Medio/Alto desde datos reales
- ✅ Calcular parámetros (a, b, c, d) de funciones automáticamente
- ✅ Elegir tipo de función (triangular vs trapezoidal) según posición

### 4. En `rule_generator.py`
- ✅ Clasificar features de centroides en conjuntos difusos
- ✅ Mapear clusters a niveles de rendimiento
- ✅ Calcular pesos de reglas desde tamaño de clusters
- ✅ Añadir reglas de casos extremos automáticamente

### 5. En `mamdani_system.py`
- ✅ Fuzzificar entradas usando funciones generadas por FCM
- ✅ Evaluar reglas con operador MIN (AND)
- ✅ Agregar salidas con operador MAX (OR)
- ✅ Desfuzzificar con método del centroide
- ✅ Clasificar resultado (Excelente/Bueno/Regular/Bajo)

---

## 📊 Ventajas del Sistema Híbrido

### vs. Sistema Difuso Tradicional (Solo Mamdani)

| Aspecto | Tradicional | Híbrido FCM + Mamdani |
|---------|-------------|----------------------|
| **Reglas** | Escritas manualmente | ✅ Aprendidas de datos |
| **Funciones de Pertenencia** | Rangos arbitrarios | ✅ Calculadas desde clusters |
| **Adaptabilidad** | Fija | ✅ Se adapta a distribución real |
| **Interpretabilidad** | Alta | ✅ Alta + respaldada por datos |
| **Mantenimiento** | Requiere experto | ✅ Automático |

### vs. Machine Learning Tradicional (Redes Neuronales, Random Forest)

| Aspecto | ML Tradicional | Híbrido FCM + Mamdani |
|---------|---------------|----------------------|
| **Interpretabilidad** | Caja negra | ✅ Reglas IF-THEN claras |
| **Explicabilidad** | Difícil | ✅ Traza completa del razonamiento |
| **Manejo de Incertidumbre** | Limitado | ✅ Natural (lógica difusa) |
| **Requisitos de Datos** | Miles de muestras | ✅ Funciona con cientos |
| **Validación por Expertos** | Difícil | ✅ Fácil (reglas legibles) |

---

## 🔬 Fundamentos Matemáticos

### Fuzzy C-Means

**Función Objetivo:**
```
J_m = Σ_i Σ_j u_ij^m ||x_i - c_j||^2
```

**Actualización de Centroides:**
```
c_j = Σ_i (u_ij^m × x_i) / Σ_i u_ij^m
```

**Actualización de Pertenencias:**
```
u_ij = 1 / Σ_k (||x_i - c_j|| / ||x_i - c_k||)^(2/(m-1))
```

### Mamdani

**Operador MIN (AND):**
```
μ_A∩B(x) = min(μ_A(x), μ_B(x))
```

**Operador MAX (OR):**
```
μ_A∪B(x) = max(μ_A(x), μ_B(x))
```

**Desfuzzificación (Centroide):**
```
y* = ∫ y × μ(y) dy / ∫ μ(y) dy
```

---

## 📝 Ejemplo Completo de Ejecución

### Entrada
```python
crisp_inputs = {
    'studytime': 7.5,      # horas/semana
    'attendance': 85.0,    # porcentaje
    'english': 80.0,       # calificación
    'math': 75.0,          # calificación
    'science': 78.0        # calificación
}
```

### Pipeline

```
1. FCM descubre 3 clusters:
   - Cluster 0 (Bajo): 35% estudiantes, centroids=[2.3, 62, 55, 52, 58]
   - Cluster 1 (Medio): 42% estudiantes, centroids=[5.8, 78, 72, 68, 71]
   - Cluster 2 (Alto): 23% estudiantes, centroids=[8.3, 92, 88, 85, 87]

2. Membership genera funciones:
   studytime:
     - Bajo: [0, 0, 2.3, 4.05]
     - Medio: [4.05, 5.8, 7.05]
     - Alto: [7.05, 8.3, 10, 10]

3. Rules extrae:
   - Regla 1: IF studytime=Bajo AND ... THEN rendimiento=Muy_Bajo (0.65)
   - Regla 2: IF studytime=Medio AND ... THEN rendimiento=Medio (0.72)
   - Regla 3: IF studytime=Alto AND ... THEN rendimiento=Muy_Alto (0.88)
   - + 3 reglas extremas

4. Mamdani fuzziica:
   studytime=7.5 → {Bajo: 0.0, Medio: 0.25, Alto: 0.75}
   attendance=85 → {Bajo: 0.0, Medio: 0.15, Alto: 0.85}
   english=80 → {Bajo: 0.0, Medio: 0.20, Alto: 0.80}
   ...

5. Evalúa reglas:
   Regla 3 activación: MIN(0.75, 0.85, 0.80, ...) × 0.88 = 0.66
   Regla Extrema activación: MIN(0.75, 0.85, 0.80, ...) × 1.0 = 0.75

6. Agrega y desfuzzifica:
   Centroide = 82.35
```

### Salida
```python
{
    'crisp_output': 82.35,
    'classification': 'Excelente 🟢',
    'activated_rules': 4,
    'main_contributors': [
        'Regla Extrema (todas altas) - activación: 0.75',
        'Regla 3 (cluster alto) - activación: 0.66'
    ]
}
```

---

## 🎓 Conclusión

Este sistema representa un **enfoque híbrido innovador** que combina:

- 🧠 **Aprendizaje automático** para descubrir patrones
- 🎯 **Razonamiento difuso** para interpretabilidad
- 📊 **Datos reales** como fuente de conocimiento

El resultado es un sistema que:
- ✅ NO requiere reglas manuales
- ✅ Se adapta automáticamente a los datos
- ✅ Produce resultados interpretables
- ✅ Traza el razonamiento completo
- ✅ Funciona con datasets pequeños/medianos

---

## 📧 Contacto y Soporte

Para preguntas sobre la arquitectura del sistema:
- Revisar este documento
- Consultar comentarios en el código fuente
- Ejecutar módulos individuales con `if __name__ == "__main__":`

---

**Versión:** 2.0 (Sistema Híbrido Automático)
**Fecha:** 2025
**Autor:** Sistema FCM + Mamdani Pipeline
