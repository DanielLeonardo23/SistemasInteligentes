# 🚀 Instrucciones de Ejecución - Sistema Híbrido FCM + Mamdani

## ✅ Sistema Reestructurado Completamente

El proyecto ha sido **completamente reestructurado** para implementar un **pipeline automático híbrido** que integra Fuzzy C-Means con el sistema de inferencia Mamdani.

---

## 📂 Archivos Creados (NUEVOS)

```
✅ data_loader.py           - Módulo de carga de datos
✅ fcm.py                   - Clustering FCM mejorado
✅ membership.py            - Generación automática de funciones de pertenencia
✅ rule_generator.py        - Extracción automática de reglas
✅ mamdani_system.py        - Motor de inferencia Mamdani
✅ ui.py                    - Componentes de visualización
✅ app_hybrid.py            - Aplicación principal (NUEVA VERSIÓN)
✅ README_ARCHITECTURE.md   - Documentación completa de arquitectura
✅ INSTRUCCIONES_EJECUCION.md - Este archivo
```

---

## 🎯 Diferencias Clave vs. Sistema Anterior

### ❌ Sistema Anterior (app.py)
- Clustering y Sistema Difuso trabajaban **independientemente**
- Funciones de pertenencia con rangos **arbitrarios**
- Reglas **manuales** (3 reglas fijas)
- Botón manual para "Importar Reglas desde FCM"
- Sin conexión automática entre módulos

### ✅ Sistema Nuevo (app_hybrid.py)
- **Pipeline 100% automático** e integrado
- Funciones de pertenencia **aprendidas desde clusters**
- Reglas **extraídas automáticamente** de patrones en datos
- **Sin intervención manual** del usuario
- Flujo único: CSV → FCM → Membership → Rules → Mamdani → Inference

---

## 🚀 Cómo Ejecutar el Sistema Nuevo

### Paso 1: Ejecutar la Aplicación

```bash
streamlit run app_hybrid.py
```

### Paso 2: Inicializar el Sistema

1. La aplicación se abrirá en tu navegador
2. En el **sidebar izquierdo**, verás:
   - Slider "Número de Clusters" (default: 3)
   - Slider "Parámetro de Fuzziness (m)" (default: 2.0)
   - Botón **"🚀 Inicializar Sistema Completo"**

3. **Haz clic en "🚀 Inicializar Sistema Completo"**

4. El sistema ejecutará automáticamente:
   ```
   📊 Paso 1/5: Cargando datos...
   ⚙️ Paso 2/5: Ejecutando Fuzzy C-Means...
   🔢 Paso 3/5: Generando funciones de pertenencia...
   📝 Paso 4/5: Extrayendo reglas difusas...
   🎯 Paso 5/5: Configurando sistema Mamdani...
   ✅ Sistema inicializado correctamente!
   ```

5. Verás un mensaje de éxito con:
   - Número de estudiantes cargados
   - Clusters descubiertos
   - Variables difusas creadas
   - Reglas generadas automáticamente

### Paso 3: Usar el Sistema

Una vez inicializado, tendrás acceso a **5 pestañas**:

#### 🎯 Pestaña 1: Predicción
- **Ajusta los sliders** con valores de entrada (studytime, attendance, etc.)
- **Haz clic en "🚀 Predecir Rendimiento"**
- El sistema mostrará:
  - Rendimiento predicho (0-100)
  - Clasificación (Excelente/Bueno/Regular/Bajo)
  - Reglas activadas
  - Explicación detallada con:
    - Fuzzificación de entradas (gráficos de barras)
    - Reglas que se activaron y con qué grado
    - Salida difusa agregada (gráfico)
    - Desfuzzificación (centroide)

#### 📊 Pestaña 2: Arquitectura del Sistema
- **Diagrama del pipeline completo**
- **Explicación detallada** de cada etapa:
  - Carga de datos
  - Clustering FCM
  - Generación de funciones de pertenencia
  - Extracción de reglas
  - Inferencia Mamdani
- **Ventajas del sistema híbrido**

#### 🔬 Pestaña 3: Clustering FCM
- **Tabla de centroides** de cada cluster
- **Estadísticas por cluster**:
  - Número de estudiantes
  - Porcentaje del total
  - Valores promedio de cada feature
- **Visualización 2D** de clusters (selecciona 2 features para graficar)

#### 📝 Pestaña 4: Reglas Difusas
- **Lista completa de reglas** generadas automáticamente
- Divididas en:
  - **Reglas desde Clustering**: Extraídas de los clusters
  - **Reglas de Casos Extremos**: Añadidas automáticamente
- Cada regla muestra:
  - Antecedentes (IF parte)
  - Consecuente (THEN parte)
  - Peso de la regla

#### 📈 Pestaña 5: Funciones de Pertenencia
- **Selector de variable** (studytime, attendance, english, etc.)
- **Gráfico interactivo** de funciones de pertenencia
- **Parámetros detallados** (a, b, c, d) de cada función

---

## 📊 Ejemplo de Uso Completo

### Entrada de Ejemplo
```
studytime = 7.5 horas
attendance = 85%
english = 80
math = 75
science = 78
```

### Proceso Automático

1. **FCM descubre** que este perfil es similar al "Cluster Alto"
2. **Membership** fuzzifica:
   - studytime=7.5 → {Bajo: 0.0, Medio: 0.25, Alto: 0.75}
   - attendance=85 → {Bajo: 0.0, Medio: 0.15, Alto: 0.85}
3. **Rules** activa:
   - Regla: IF studytime=Alto AND attendance=Alto... THEN rendimiento=Muy_Alto (activación: 0.75)
4. **Mamdani** agrega y desfuzzifica
5. **Resultado**: Rendimiento = 82.35 → Excelente 🟢

---

## 🔍 Verificación de la Integración

Para verificar que todo funciona correctamente:

### ✅ Checklist de Verificación

1. **¿El sistema se inicializa sin errores?**
   - Debe mostrar "✅ Sistema inicializado correctamente!"

2. **¿Se generan reglas automáticamente?**
   - Ir a pestaña "Reglas Difusas"
   - Debe haber al menos 6 reglas (3 desde clusters + 3 extremas)

3. **¿Las funciones de pertenencia tienen parámetros basados en clusters?**
   - Ir a pestaña "Funciones de Pertenencia"
   - Seleccionar "studytime"
   - Los parámetros NO deben ser [0, 33, 66, 100] (rangos arbitrarios)
   - Deben ser valores como [0, 0, 2.5, 4.15] (desde centroides)

4. **¿La predicción explica su razonamiento?**
   - Ir a pestaña "Predicción"
   - Ajustar sliders y predecir
   - Debe mostrar:
     - Gráficos de fuzzificación
     - Lista de reglas activadas
     - Gráfico de salida difusa

5. **¿La pestaña Arquitectura muestra el pipeline?**
   - Ir a pestaña "Arquitectura del Sistema"
   - Debe mostrar diagrama ASCII del flujo
   - Debe tener 5 expandibles explicando cada etapa

---

## 🐛 Solución de Problemas

### Error: "No se encontró el archivo bd_students_per_v2.csv"

**Solución:**
```bash
# Asegúrate de que el CSV está en la misma carpeta que app_hybrid.py
ls bd_students_per_v2.csv
```

### Error: "ModuleNotFoundError: No module named 'data_loader'"

**Solución:**
```bash
# Verifica que todos los archivos estén presentes:
ls data_loader.py fcm.py membership.py rule_generator.py mamdani_system.py ui.py
```

### El sistema se inicializa pero no muestra resultados

**Solución:**
- Asegúrate de hacer clic en **"🚀 Inicializar Sistema Completo"** primero
- Espera a que aparezca el mensaje de éxito
- Luego navega a las pestañas

### Las reglas no parecen automáticas

**Solución:**
- Ve a pestaña "Reglas Difusas"
- Si ves reglas como "IF studytime=Alto AND attendance=Alto THEN rendimiento=Muy_Alto (weight=0.88)"
- El peso diferente de 1.0 indica que vienen del clustering ✅
- Si todos los pesos son 1.0, reinicia la aplicación

---

## 📚 Documentación Adicional

### Para entender la arquitectura completa:
```bash
# Leer documentación de arquitectura
cat README_ARCHITECTURE.md
```

### Para probar módulos individuales:
```bash
# Probar carga de datos
python data_loader.py

# Probar clustering FCM
python fcm.py

# Ver otros ejemplos en cada archivo
```

### Para modificar parámetros del sistema:

Edita `app_hybrid.py`:
```python
# Línea ~46: Cambiar número de clusters por defecto
n_clusters = st.slider(
    "Número de Clusters",
    min_value=2,
    max_value=5,
    value=3,  # <-- Cambiar aquí
    ...
)

# Línea ~51: Cambiar parámetro de fuzziness por defecto
fcm_m = st.slider(
    "Parámetro de Fuzziness (m)",
    min_value=1.5,
    max_value=3.0,
    value=2.0,  # <-- Cambiar aquí
    ...
)
```

---

## 🎓 Conceptos Clave para Entender el Sistema

### 1. ¿Qué hace el Clustering FCM?
Agrupa automáticamente a los estudiantes en 3-5 grupos según similitudes:
- Grupo "Bajo rendimiento": Pocas horas de estudio, baja asistencia, notas bajas
- Grupo "Rendimiento medio": Características intermedias
- Grupo "Alto rendimiento": Muchas horas de estudio, alta asistencia, notas altas

### 2. ¿Cómo se generan las Funciones de Pertenencia?
Desde los centroides de los clusters:
```
Si Cluster Bajo tiene centroide studytime=2.5
y Cluster Medio tiene centroide studytime=5.8
→ El límite entre "Bajo" y "Medio" es (2.5+5.8)/2 = 4.15
```

### 3. ¿Cómo se extraen las Reglas?
Para cada cluster:
```
1. Mirar el centroide: [studytime=2.3, attendance=62, english=55]
2. Clasificar cada valor:
   - studytime=2.3 es "Bajo" (porque está cerca del centroide del cluster bajo)
   - attendance=62 es "Medio"
   - english=55 es "Bajo"
3. Crear regla: IF studytime=Bajo AND attendance=Medio AND english=Bajo
                 THEN rendimiento=Bajo
```

### 4. ¿Cómo hace la Predicción Mamdani?
```
1. Fuzzifica entradas (convierte números a grados de pertenencia)
2. Evalúa qué reglas se activan
3. Combina las salidas de todas las reglas activadas
4. Desfuzzifica (convierte de nuevo a número)
```

---

## ✨ Resumen

**Sistema Anterior:**
- Clustering y Difuso separados
- Reglas manuales
- Funciones arbitrarias

**Sistema Nuevo:**
- ✅ Pipeline automático integrado
- ✅ Reglas aprendidas de datos
- ✅ Funciones basadas en clusters
- ✅ Sin intervención manual
- ✅ Completamente trazable y explicable

---

## 📧 Próximos Pasos

1. **Ejecutar** `streamlit run app_hybrid.py`
2. **Inicializar** el sistema
3. **Explorar** las 5 pestañas
4. **Experimentar** con diferentes valores de entrada
5. **Leer** `README_ARCHITECTURE.md` para entender detalles técnicos

---

**¡El sistema está listo para usar! 🚀**
