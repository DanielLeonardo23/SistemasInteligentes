"""
===============================================================================
MÓDULO: USER INTERFACE COMPONENTS
===============================================================================
Propósito: Componentes de visualización para Streamlit que explican el
           funcionamiento del sistema híbrido FCM + Mamdani.

Este módulo contiene funciones para mostrar:
    - Arquitectura del sistema
    - Flujo de datos
    - Resultados de inferencia
    - Explicaciones dinámicas

===============================================================================
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
from typing import Dict, List


def show_architecture_section():
    """
    Muestra la sección de arquitectura del sistema.

    Esta es la sección principal que explica cómo funciona el sistema
    híbrido FCM + Mamdani de principio a fin.
    """
    st.header("📊 Arquitectura y Flujo del Sistema Híbrido")
    st.markdown("---")

    # Diagrama del pipeline
    st.subheader("🔄 Pipeline de Procesamiento")

    st.markdown("""
    ```
    ┌─────────────────────────────────────────────────────────────────┐
    │                      SISTEMA HÍBRIDO                            │
    │         Fuzzy C-Means + Mamdani Fuzzy Inference                │
    └─────────────────────────────────────────────────────────────────┘

    📊 CSV               ⚙️ FCM           🔢 Membership     📝 Rules
    (Datos Reales)    (Clustering)      (Generación)    (Extracción)
         │                 │                  │              │
         ↓                 ↓                  ↓              ↓
    ┌──────────┐     ┌──────────┐      ┌──────────┐   ┌──────────┐
    │  Cargar  │────▶│  Agrupar │─────▶│ Convertir│──▶│  Crear   │
    │   Data   │     │Estudiantes│     │ Clusters │   │  Reglas  │
    │          │     │  (Bajo,  │     │    a     │   │ IF-THEN  │
    │          │     │  Medio,  │     │ Funciones│   │          │
    │          │     │   Alto)  │     │  Difusas │   │          │
    └──────────┘     └──────────┘      └──────────┘   └──────────┘
                                                             │
                                                             ↓
                                                       ┌──────────┐
                      🎯 Inferencia  ◀─────────────────│ Sistema  │
                      (Predicción)                     │ Mamdani  │
                                                       └──────────┘
    ```
    """)

    st.markdown("---")

    # Explicación detallada de cada etapa
    st.subheader("🔍 Explicación Detallada de Cada Etapa")

    # ETAPA 1
    with st.expander("📊 ETAPA 1: Carga de Datos Reales", expanded=False):
        st.markdown("""
        ### ¿Qué hace?
        Lee el archivo CSV con información real de estudiantes.

        ### ¿Cómo interviene la IA?
        - **Automático**: Calcula rendimiento como promedio de 5 materias
        - **Automático**: Detecta valores faltantes
        - **Automático**: Valida integridad de datos

        ### Datos de entrada:
        - `studytime`: Horas de estudio semanales
        - `attendance`: Porcentaje de asistencia
        - `english`, `math`, `science`: Calificaciones (0-100)
        - `social_science`, `art_culture`: Calificaciones adicionales

        ### Salida:
        - Variable calculada: `rendimiento` = promedio de las 5 materias
        - DataFrame listo para análisis

        ### ⚙️ Módulo: `data_loader.py`
        """)

    # ETAPA 2
    with st.expander("⚙️ ETAPA 2: Clusterización Inteligente (FCM)", expanded=False):
        st.markdown("""
        ### ¿Qué hace?
        Agrupa automáticamente a los estudiantes según patrones similares.

        ### ¿Cómo interviene la IA?
        - **Descubre grupos naturales**: El sistema encuentra 3 perfiles:
          - **Cluster 0 (Bajo rendimiento)**: Estudiantes con pocas horas de estudio,
            baja asistencia y calificaciones bajas
          - **Cluster 1 (Rendimiento medio)**: Características intermedias
          - **Cluster 2 (Alto rendimiento)**: Muchas horas de estudio,
            alta asistencia y calificaciones altas

        - **Calcula centroides**: Cada grupo tiene un "estudiante promedio"
        - **Asignaciones difusas**: Un estudiante puede pertenecer 70% al grupo
          medio y 30% al grupo alto

        ### Algoritmo:
        1. Inicializar pertenencias aleatorias
        2. Calcular centroides: C[j] = Σ(u[i,j]^m * x[i]) / Σ(u[i,j]^m)
        3. Calcular distancias: d[i,j] = ||x[i] - C[j]||
        4. Actualizar pertenencias: u[i,j] = 1 / Σ(d[i,j]/d[i,k])^(2/(m-1))
        5. Repetir hasta convergencia

        ### Salida:
        - Centroides de cada cluster
        - Matriz de pertenencia difusa
        - Estadísticas por cluster

        ### ⚙️ Módulo: `fcm.py`
        """)

    # ETAPA 3
    with st.expander("🔢 ETAPA 3: Generación de Funciones de Pertenencia", expanded=False):
        st.markdown("""
        ### ¿Qué hace?
        Convierte números de clusters en conjuntos difusos como "Bajo", "Medio", "Alto".

        ### ¿Cómo interviene la IA?
        - **NO usa rangos arbitrarios** (típico: 0-33=Bajo, 33-66=Medio, 66-100=Alto)
        - **APRENDE de los datos reales**: Los rangos se calculan desde los centroides

        ### Ejemplo práctico:
        Si el clustering descubre:
        - Cluster Bajo: studytime centroide = 2.5 horas
        - Cluster Medio: studytime centroide = 5.8 horas
        - Cluster Alto: studytime centroide = 8.3 horas

        El sistema crea funciones:
        - **Bajo**: Trapezoidal [0, 0, 2.5, 4.15]
        - **Medio**: Triangular [4.15, 5.8, 7.05]
        - **Alto**: Trapezoidal [7.05, 8.3, 10, 10]

        ### Tipos de funciones:
        - **Triangular**: Para conjuntos intermedios
        - **Trapezoidal**: Para extremos (captura mejor valores límite)

        ### Salida:
        - Variables difusas para TODAS las features
        - Variable de salida: `rendimiento` con 5 conjuntos
          (Muy_Bajo, Bajo, Medio, Alto, Muy_Alto)

        ### ⚙️ Módulo: `membership.py`
        """)

    # ETAPA 4
    with st.expander("📝 ETAPA 4: Extracción Automática de Reglas", expanded=False):
        st.markdown("""
        ### ¿Qué hace?
        Genera reglas IF-THEN automáticamente desde los clusters descubiertos.

        ### ¿Cómo interviene la IA?
        1. **Analiza cada cluster** y determina características dominantes
        2. **Clasifica features** del centroide en Bajo/Medio/Alto
        3. **Mapea clusters** a niveles de rendimiento
        4. **Calcula pesos** basados en tamaño del cluster

        ### Ejemplo de reglas generadas:

        **Regla 1** (desde Cluster 0 - Bajo rendimiento):
        ```
        IF studytime=Bajo AND attendance=Bajo AND english=Bajo
        THEN rendimiento=Muy_Bajo (weight=0.65)
        ```

        **Regla 2** (desde Cluster 1 - Rendimiento medio):
        ```
        IF studytime=Medio AND attendance=Medio AND english=Medio
        THEN rendimiento=Medio (weight=0.72)
        ```

        **Regla 3** (desde Cluster 2 - Alto rendimiento):
        ```
        IF studytime=Alto AND attendance=Alto AND english=Alto
        THEN rendimiento=Muy_Alto (weight=0.88)
        ```

        ### Reglas adicionales:
        El sistema añade reglas de casos extremos:
        - Todas altas → Muy_Alto
        - Todas bajas → Muy_Bajo
        - Todas medias → Medio

        ### Salida:
        - Lista de reglas IF-THEN (típicamente 6-8 reglas)
        - Cada regla con su peso de confianza

        ### ⚙️ Módulo: `rule_generator.py`
        """)

    # ETAPA 5
    with st.expander("🎯 ETAPA 5: Inferencia Mamdani", expanded=False):
        st.markdown("""
        ### ¿Qué hace?
        Usa las reglas y funciones de pertenencia para predecir el rendimiento.

        ### ¿Cómo interviene la IA?
        Ejecuta el algoritmo de inferencia difusa en 5 pasos:

        #### 1️⃣ FUZZIFICACIÓN
        Convierte valores numéricos en grados de pertenencia:
        ```
        studytime = 7.5 horas
        → Bajo: μ = 0.0
        → Medio: μ = 0.25
        → Alto: μ = 0.75
        ```

        #### 2️⃣ EVALUACIÓN DE REGLAS (Operador MIN)
        Para cada regla, calcula activación:
        ```
        Regla: IF studytime=Alto AND attendance=Alto THEN rendimiento=Muy_Alto
        Activación = MIN(0.75, 0.85) * peso = 0.75 * 1.0 = 0.75
        ```

        #### 3️⃣ IMPLICACIÓN
        Recorta la función de consecuente a la altura de activación:
        ```
        Función Muy_Alto(x) recortada a μ = 0.75
        ```

        #### 4️⃣ AGREGACIÓN (Operador MAX)
        Combina todas las salidas de reglas activadas:
        ```
        Salida_final(x) = MAX(Salida_regla1(x), Salida_regla2(x), ...)
        ```

        #### 5️⃣ DESFUZZIFICACIÓN (Método del Centroide)
        Convierte salida difusa a número crisp:
        ```
        y* = Σ(y_i * μ(y_i)) / Σμ(y_i)
        ```

        ### Salida:
        - **Rendimiento predicho**: Valor numérico (0-100)
        - **Clasificación**: Excelente/Bueno/Regular/Bajo
        - **Reglas activadas**: Qué reglas influyeron
        - **Grados de pertenencia**: Cómo se fuzzificaron las entradas

        ### ⚙️ Módulo: `mamdani_system.py`
        """)

    st.markdown("---")

    # Ventajas del sistema híbrido
    st.subheader("✨ Ventajas del Sistema Híbrido FCM + Mamdani")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### 🎯 Aprendizaje desde Datos Reales
        - NO usa reglas inventadas manualmente
        - Descubre patrones ocultos en los datos
        - Se adapta a la distribución real de estudiantes

        ### 🧠 Interpretabilidad
        - Reglas en lenguaje humano (IF-THEN)
        - Explicación clara de cada predicción
        - Trazabilidad completa del razonamiento
        """)

    with col2:
        st.markdown("""
        ### 🔄 Razonamiento Difuso
        - Captura incertidumbre ("más o menos")
        - Transiciones suaves entre categorías
        - Maneja datos imprecisos o incompletos

        ### 📊 Basado en Evidencia
        - Cada regla respaldada por datos reales
        - Pesos calculados desde tamaños de clusters
        - Validable con métricas estadísticas
        """)


def show_inference_explanation(inference_details: Dict, crisp_inputs: Dict):
    """
    Muestra explicación dinámica de cómo se llegó al resultado.

    Args:
        inference_details: Detalles de la inferencia
        crisp_inputs: Valores de entrada
    """
    st.subheader("🔍 Explicación de la Predicción")

    # Mostrar entradas fuzzificadas
    st.markdown("### 1. Fuzzificación de Entradas")

    fuzzified = inference_details.get('fuzzified_inputs', {})

    cols = st.columns(min(len(crisp_inputs), 3))

    for idx, (var_name, value) in enumerate(crisp_inputs.items()):
        with cols[idx % len(cols)]:
            st.markdown(f"**{var_name.replace('_', ' ').title()}**")
            st.write(f"Valor: `{value:.2f}`")

            if var_name in fuzzified:
                memberships = fuzzified[var_name]
                active_sets = {k: v for k, v in memberships.items() if v > 0.01}

                if active_sets:
                    fig = go.Figure(data=[
                        go.Bar(
                            x=list(active_sets.keys()),
                            y=list(active_sets.values()),
                            marker_color='lightblue',
                            text=[f"{v:.2f}" for v in active_sets.values()],
                            textposition='auto'
                        )
                    ])
                    fig.update_layout(
                        yaxis_title="Grado μ",
                        yaxis_range=[0, 1],
                        height=200,
                        showlegend=False,
                        margin=dict(l=0, r=0, t=0, b=0)
                    )
                    st.plotly_chart(fig, use_container_width=True, key=f"plot_{var_name}_{idx}")

    # Mostrar reglas activadas
    st.markdown("### 2. Reglas Activadas")

    activated_rules = inference_details.get('activated_rules', [])

    if activated_rules:
        for rule_info in activated_rules:
            rule = rule_info['rule']
            activation = rule_info['activation']

            with st.expander(f"📌 {rule} - Activación: {activation:.3f}", expanded=False):
                st.markdown("**Antecedentes:**")
                for var, fuzzy_set in rule.antecedents.items():
                    if var in fuzzified:
                        degree = fuzzified[var].get(fuzzy_set, 0.0)
                        st.write(f"  • {var} es {fuzzy_set}: μ = {degree:.3f}")

                st.markdown(f"**Consecuente:** {rule.consequent[0]} = {rule.consequent[1]}")
                st.markdown(f"**Peso de la regla:** {rule.weight:.3f}")
                st.markdown(f"**Activación final:** MIN(antecedentes) × peso = {activation:.3f}")
    else:
        st.info("No se activaron reglas significativamente.")

    # Mostrar salida difusa
    st.markdown("### 3. Salida Difusa Agregada")

    fuzzy_output = inference_details.get('fuzzy_output', [])
    x_range = inference_details.get('x_range', [])
    crisp_output = inference_details.get('crisp_output', 0)

    if len(fuzzy_output) > 0:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=x_range,
            y=fuzzy_output,
            fill='tozeroy',
            name='Salida Agregada',
            line=dict(color='blue', width=2),
            fillcolor='rgba(0, 100, 255, 0.3)'
        ))

        fig.add_vline(
            x=crisp_output,
            line_dash="dash",
            line_color="red",
            line_width=3,
            annotation_text=f"Centroide: {crisp_output:.2f}",
            annotation_position="top"
        )

        fig.update_layout(
            title="Agregación (MAX) y Desfuzzificación (Centroide)",
            xaxis_title="Rendimiento",
            yaxis_title="Grado de Pertenencia μ",
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    # Clasificación final
    st.markdown("### 4. Clasificación Final")

    classification = inference_details.get('classification', 'Desconocido')

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Rendimiento Predicho", f"{crisp_output:.2f}")

    with col2:
        st.metric("Clasificación", classification)

    with col3:
        st.metric("Reglas Activadas", len(activated_rules))

    # ===================================================================
    # NUEVA SECCIÓN: INTERPRETACIÓN Y CONCLUSIÓN
    # ===================================================================

    st.markdown("### 5. 💡 Interpretación y Conclusión")

    st.markdown("---")

    # Verificar si se usó modo por defecto
    if 'default_mode' in inference_details and inference_details['default_mode']:
        st.warning("""
        ⚠️ **MODO POR DEFECTO ACTIVADO**

        **Ninguna regla alcanzó el umbral de activación (α > 0.01)**

        Esto puede ocurrir cuando:
        - Los valores de entrada no coinciden bien con ningún patrón conocido
        - Las reglas son muy específicas y restrictivas
        - El estudiante tiene un perfil único no representado en los datos de entrenamiento

        **Solución aplicada:**
        El sistema ha devuelto el **valor medio** del rango de rendimiento como predicción por defecto.

        **Recomendaciones:**
        - Considera añadir reglas manuales más flexibles que cubran este caso
        - Revisa si los valores de entrada son realistas
        - Verifica que las variables estén en rangos esperados
        """)

        st.info(f"""
        **Cálculo del valor por defecto:**

        Valor = (Mínimo + Máximo) / 2

        En tu sistema:
        - Rango de rendimiento: [0, 100]
        - Valor por defecto: {crisp_output:.2f}
        """)

        # No mostrar el resto de la interpretación si no hay reglas activadas
        return

    # Análisis detallado (solo si hay reglas activadas)
    if activated_rules:
        # Ordenar reglas por activación
        sorted_rules = sorted(activated_rules, key=lambda x: x['activation'], reverse=True)
        top_rule = sorted_rules[0]

        st.markdown("#### 🎯 Análisis del Razonamiento Difuso")

        # Encontrar cuál regla contribuyó más
        st.success(f"""
        **Regla Principal Activada:**

        `{top_rule['rule']}`

        **Grado de Activación:** {top_rule['activation']:.3f} ({top_rule['activation']*100:.1f}%)

        Esta regla tuvo la mayor influencia en el resultado final.
        """)

        # Explicar por qué se activó esta regla
        st.markdown("**¿Por qué se activó esta regla?**")

        rule = top_rule['rule']
        explanation_parts = []

        for var, fuzzy_set in rule.antecedents.items():
            if var in crisp_inputs and var in fuzzified:
                value = crisp_inputs[var]
                degree = fuzzified[var].get(fuzzy_set, 0.0)

                if degree > 0.01:
                    explanation_parts.append(
                        f"- Tu **{var}** = `{value:.2f}` pertenece a **{fuzzy_set}** con grado μ = `{degree:.3f}`"
                    )

        for part in explanation_parts:
            st.write(part)

        st.info(f"""
        La activación final de **{top_rule['activation']:.3f}** se calculó usando:

        - **Operador MIN (AND):** Toma el mínimo de todos los grados de pertenencia
        - **Peso de la regla:** {rule.weight:.3f}
        - **Resultado:** MIN({', '.join([f"{fuzzified[v].get(s, 0.0):.3f}" for v, s in rule.antecedents.items() if v in fuzzified])}) × {rule.weight:.3f} = {top_rule['activation']:.3f}
        """)

        # Mostrar contribución de cada regla
        st.markdown("#### 📊 Contribución de Todas las Reglas")

        # Crear gráfico de barras con contribuciones
        fig_contrib = go.Figure()

        rule_names = [f"Regla {r['index']+1}" for r in sorted_rules[:5]]  # Top 5
        activations = [r['activation'] for r in sorted_rules[:5]]

        fig_contrib.add_trace(go.Bar(
            x=rule_names,
            y=activations,
            marker_color=['#28a745' if i == 0 else '#6c757d' for i in range(len(rule_names))],
            text=[f"{a:.3f}" for a in activations],
            textposition='auto'
        ))

        fig_contrib.update_layout(
            title="Top 5 Reglas por Activación",
            xaxis_title="Regla",
            yaxis_title="Grado de Activación",
            yaxis_range=[0, 1],
            height=300
        )

        st.plotly_chart(fig_contrib, use_container_width=True)

        # Interpretación en lenguaje natural
        st.markdown("#### 📝 Conclusión en Lenguaje Natural")

        # Analizar las variables de entrada
        high_vars = []
        medium_vars = []
        low_vars = []

        for var, memberships in fuzzified.items():
            if 'Alto' in memberships and memberships['Alto'] > 0.5:
                high_vars.append(var)
            elif 'Medio' in memberships and memberships['Medio'] > 0.5:
                medium_vars.append(var)
            elif 'Bajo' in memberships and memberships['Bajo'] > 0.5:
                low_vars.append(var)

        conclusion_text = f"Basado en el análisis difuso de tus datos:\n\n"

        if high_vars:
            conclusion_text += f"✅ **Fortalezas:** Tienes valores **altos** en: {', '.join(high_vars)}\n\n"

        if medium_vars:
            conclusion_text += f"⚠️ **Áreas de mejora:** Tienes valores **medios** en: {', '.join(medium_vars)}\n\n"

        if low_vars:
            conclusion_text += f"❌ **Debilidades:** Tienes valores **bajos** en: {', '.join(low_vars)}\n\n"

        # Conclusión final según rendimiento
        if crisp_output >= 80:
            conclusion_text += f"""
**🎉 Resultado Final:** Tu rendimiento académico predicho es **{crisp_output:.2f}** (Excelente).

El sistema difuso indica que tu perfil académico es muy fuerte. Continúa con tus buenos hábitos de estudio.
"""
        elif crisp_output >= 60:
            conclusion_text += f"""
**👍 Resultado Final:** Tu rendimiento académico predicho es **{crisp_output:.2f}** (Bueno).

El sistema difuso sugiere que tienes un buen rendimiento general. Enfócate en mejorar las áreas identificadas como "medias" o "bajas" para alcanzar la excelencia.
"""
        elif crisp_output >= 40:
            conclusion_text += f"""
**⚠️ Resultado Final:** Tu rendimiento académico predicho es **{crisp_output:.2f}** (Regular).

El sistema difuso indica que hay espacio significativo para mejorar. Considera aumentar tus horas de estudio, asistencia, o enfocarte en las materias donde tienes calificaciones más bajas.
"""
        else:
            conclusion_text += f"""
**❌ Resultado Final:** Tu rendimiento académico predicho es **{crisp_output:.2f}** (Bajo).

El sistema difuso sugiere que necesitas hacer cambios importantes en tu estrategia de estudio. Aumenta significativamente tus horas de estudio y asistencia a clases.
"""

        st.markdown(conclusion_text)

        # Recomendaciones específicas
        st.markdown("#### 💡 Recomendaciones Personalizadas")

        recommendations = []

        # Analizar cada variable y dar recomendación
        for var, value in crisp_inputs.items():
            if var in fuzzified:
                memberships = fuzzified[var]

                if 'Bajo' in memberships and memberships['Bajo'] > 0.5:
                    if var == 'studytime':
                        recommendations.append(f"📚 Aumenta tus horas de estudio semanales (actualmente: {value:.1f})")
                    elif var == 'attendance':
                        recommendations.append(f"📅 Mejora tu asistencia a clases (actualmente: {value:.1f}%)")
                    elif var in ['english', 'math', 'science']:
                        recommendations.append(f"📖 Dedica más tiempo a {var.title()} (calificación actual: {value:.1f})")

        if recommendations:
            for rec in recommendations:
                st.write(f"- {rec}")
        else:
            st.success("¡Excelente! Mantén tus buenos hábitos de estudio.")

    else:
        st.warning("""
        **No se activaron reglas significativamente.**

        Esto puede deberse a que tus valores de entrada están en zonas de transición entre
        los conjuntos difusos. Intenta ajustar los valores o revisa las funciones de pertenencia.
        """)

    st.markdown("---")


def show_cluster_visualization(fcm_model, feature_names: List[str]):
    """
    Visualiza los clusters descubiertos por FCM.

    Args:
        fcm_model: Modelo FCM entrenado
        feature_names: Nombres de features
    """
    st.subheader("🔬 Clusters Descubiertos por FCM")

    centroids = fcm_model.get_centroids()
    cluster_stats = fcm_model.get_cluster_statistics()

    # Tabla de centroides
    centroids_df = pd.DataFrame(
        centroids,
        columns=feature_names,
        index=[f"Cluster {i}" for i in range(fcm_model.n_clusters)]
    )

    st.dataframe(centroids_df, use_container_width=True)

    # Estadísticas
    col1, col2, col3 = st.columns(3)

    for idx, stats in enumerate(cluster_stats):
        with [col1, col2, col3][idx]:
            st.metric(
                f"Cluster {idx}",
                f"{stats['size']} estudiantes",
                f"{stats['percentage']:.1f}%"
            )


# ===============================================================================
# FUNCIONES AUXILIARES
# ===============================================================================

def create_pipeline_diagram():
    """Crea diagrama visual del pipeline."""
    # Esta función podría generar un diagrama más sofisticado con Plotly
    pass
