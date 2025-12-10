"""
===============================================================================
APLICACIÓN PRINCIPAL: SISTEMA HÍBRIDO FCM + MAMDANI
===============================================================================
Sistema Automático de Predicción de Rendimiento Académico

PIPELINE COMPLETO (100% AUTOMÁTICO):
    CSV → FCM → Membership Functions → Rule Generation → Mamdani → Inference

Este archivo integra TODOS los módulos en un flujo automático sin intervención
manual del usuario.

Módulos utilizados:
    - data_loader.py: Carga de datos
    - fcm.py: Clustering difuso
    - membership.py: Generación de funciones de pertenencia
    - rule_generator.py: Extracción de reglas
    - mamdani_system.py: Motor de inferencia
    - ui.py: Componentes de visualización

===============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List

# Importar módulos del sistema
from data_loader import DataLoader
from fcm import FuzzyCMeansClusterer
from membership import MembershipFunctionGenerator
from rule_generator import RuleGenerator
from mamdani_system import MamdaniFuzzySystem
import ui

# ===============================================================================
# CONFIGURACIÓN DE LA PÁGINA
# ===============================================================================

st.set_page_config(
    page_title="Sistema Híbrido FCM + Mamdani",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===============================================================================
# TÍTULO Y DESCRIPCIÓN
# ===============================================================================

st.title("🎓 Sistema Híbrido de Lógica Difusa")
st.markdown("### Fuzzy C-Means + Mamdani Inference System")
st.markdown("""
**Sistema de predicción de rendimiento académico** que combina:
- 🧠 **Aprendizaje automático** (Fuzzy C-Means)
- 🎯 **Razonamiento difuso** (Mamdani)
- 📊 **Datos reales** de estudiantes
""")
st.markdown("---")

# ===============================================================================
# ESTADO DE LA SESIÓN
# ===============================================================================

if 'system_initialized' not in st.session_state:
    st.session_state.system_initialized = False
    st.session_state.fcm_model = None
    st.session_state.fuzzy_variables = None
    st.session_state.rules = None
    st.session_state.mamdani_system = None
    st.session_state.data_loader = None
    st.session_state.feature_names = None

# ===============================================================================
# SIDEBAR: CONFIGURACIÓN
# ===============================================================================

with st.sidebar:
    st.header("⚙️ Configuración del Sistema")

    st.markdown("### Parámetros de Clustering")

    n_clusters = st.slider(
        "Número de Clusters",
        min_value=2,
        max_value=5,
        value=3,
        help="Número de grupos de estudiantes a descubrir"
    )

    fcm_m = st.slider(
        "Parámetro de Fuzziness (m)",
        min_value=1.5,
        max_value=3.0,
        value=2.0,
        step=0.1,
        help="Controla qué tan difusas son las asignaciones. m=2 es estándar."
    )

    st.markdown("---")

    # Botón para validar número óptimo de clusters
    st.markdown("### 🔍 Validación de Clusters")
    
    if st.button("📊 Encontrar Número Óptimo", use_container_width=True):
        with st.spinner("Analizando dataset..."):
            from cluster_validator import ClusterValidator
            
            # Cargar datos
            data_loader = DataLoader()
            df = data_loader.load_data()
            data, feature_names = data_loader.get_features_for_clustering()
            
            # Ejecutar validación
            validator = ClusterValidator()
            result = validator.find_optimal_clusters(data, k_range=(2, 8), m=fcm_m)
            
            # Mostrar resultados
            with st.expander("📊 Resultados de Validación", expanded=True):
                st.success(f"**Número óptimo recomendado: {result['optimal_k']} clusters**")
                
                st.markdown("---")
                
                # Gráficos
                fig = validator.plot_validation_metrics()
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("---")
                
                # Tabla resumen
                st.markdown("### 📋 Tabla Resumen")
                summary_df = validator.get_summary_table()
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
                
                st.info("""
                **Cómo interpretar:**
                - 📉 **Inercia (↓):** Busca el "codo" donde la reducción se hace más lenta
                - 📊 **Silhouette (↑):** Valores cercanos a 1 = clusters bien separados
                - 📈 **Davies-Bouldin (↓):** Valores bajos = clusters compactos y separados
                """)
    
    st.markdown("---")

    # Botón para inicializar/reinicializar el sistema
    if st.button("🚀 Inicializar Sistema Completo", type="primary", use_container_width=True):
        with st.spinner("Ejecutando pipeline completo..."):

            # =====================================================================
            # PIPELINE AUTOMÁTICO - INICIO
            # =====================================================================

            progress_bar = st.progress(0)
            status_text = st.empty()

            try:
                # PASO 1: Cargar datos
                status_text.text("📊 Paso 1/5: Cargando datos...")
                progress_bar.progress(10)

                data_loader = DataLoader()
                df = data_loader.load_data()
                data, feature_names = data_loader.get_features_for_clustering()

                st.session_state.data_loader = data_loader
                st.session_state.feature_names = feature_names

                progress_bar.progress(20)

                # PASO 2: Clustering FCM
                status_text.text("⚙️ Paso 2/5: Ejecutando Fuzzy C-Means...")
                progress_bar.progress(30)

                fcm = FuzzyCMeansClusterer(
                    n_clusters=n_clusters,
                    m=fcm_m,
                    max_iter=150,
                    error=1e-6,
                    random_state=42
                )
                fcm.fit(data, feature_names)

                st.session_state.fcm_model = fcm

                progress_bar.progress(50)

                # PASO 3: Generar funciones de pertenencia
                status_text.text("🔢 Paso 3/5: Generando funciones de pertenencia...")
                progress_bar.progress(60)

                mf_generator = MembershipFunctionGenerator()
                fuzzy_variables = mf_generator.generate_from_fcm(fcm, target_range=(0, 100))

                st.session_state.fuzzy_variables = fuzzy_variables

                progress_bar.progress(70)

                # PASO 4: Extraer reglas
                status_text.text("📝 Paso 4/5: Extrayendo reglas difusas...")
                progress_bar.progress(80)

                rule_gen = RuleGenerator()
                rules = rule_gen.generate_from_fcm(fcm, fuzzy_variables, 'rendimiento')

                st.session_state.rules = rules

                progress_bar.progress(85)

                # PASO 5: Configurar sistema Mamdani
                status_text.text("🎯 Paso 5/5: Configurando sistema Mamdani...")
                progress_bar.progress(90)

                mamdani_system = MamdaniFuzzySystem()

                # Añadir variables de entrada
                for feat_name in feature_names:
                    mamdani_system.add_input_variable(fuzzy_variables[feat_name])

                # Añadir variable de salida
                mamdani_system.add_output_variable(fuzzy_variables['rendimiento'])

                # Añadir reglas
                mamdani_system.add_rules(rules)

                st.session_state.mamdani_system = mamdani_system
                st.session_state.system_initialized = True

                progress_bar.progress(100)
                status_text.text("✅ Sistema inicializado correctamente!")

                # =====================================================================
                # PIPELINE AUTOMÁTICO - FIN
                # =====================================================================

                st.success(f"""
                ✅ **Sistema híbrido configurado correctamente!**

                - 📊 Datos cargados: {len(df)} estudiantes
                - ⚙️ Clusters descubiertos: {n_clusters}
                - 🔢 Variables difusas: {len(fuzzy_variables)}
                - 📝 Reglas generadas: {len(rules)}
                - 🎯 Sistema Mamdani listo
                """)

            except Exception as e:
                st.error(f"❌ Error al inicializar el sistema: {str(e)}")
                st.exception(e)

    st.markdown("---")

    # Información del sistema
    if st.session_state.system_initialized:
        st.success("✅ Sistema inicializado")

        st.markdown("### Estado del Sistema")
        st.info(f"""
        **Clusters:** {st.session_state.fcm_model.n_clusters}
        **Variables:** {len(st.session_state.feature_names)}
        **Reglas:** {len(st.session_state.rules)}
        **Iteraciones FCM:** {st.session_state.fcm_model.n_iterations}
        """)
    else:
        st.warning("⚠️ Sistema no inicializado")
        st.info("Haz clic en '🚀 Inicializar Sistema Completo' para comenzar")

# ===============================================================================
# TABS PRINCIPALES
# ===============================================================================

if st.session_state.system_initialized:
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🎯 Predicción",
        "📊 Arquitectura del Sistema",
        "🔬 Clustering FCM",
        "📝 Reglas Difusas",
        "📈 Funciones de Pertenencia",
        "📁 Dataset Completo"
    ])

    # ===========================================================================
    # TAB 1: PREDICCIÓN
    # ===========================================================================

    with tab1:
        st.header("🎯 Predicción de Rendimiento Académico")

        st.markdown("""
        Ajusta los valores de las variables de entrada y el sistema predecirá
        automáticamente el rendimiento académico usando el pipeline completo:

        **CSV → FCM → Funciones → Reglas → Mamdani → Predicción**
        """)

        st.markdown("---")

        # Sliders para entradas
        st.subheader("📊 Valores de Entrada")

        feature_names = st.session_state.feature_names
        fuzzy_vars = st.session_state.fuzzy_variables

        # Botón para rellenar automáticamente con datos del dataset
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])

        with col_btn1:
            if st.button("🎲 Rellenar Automáticamente", help="Cargar valores aleatorios de un estudiante del dataset"):
                # Obtener un estudiante aleatorio del dataset
                df = st.session_state.data_loader.get_full_dataframe()
                random_student = df.sample(n=1).iloc[0]

                # Guardar en session state para usar en sliders
                if 'random_values' not in st.session_state:
                    st.session_state.random_values = {}

                for feat_name in feature_names:
                    if feat_name in random_student:
                        st.session_state.random_values[feat_name] = float(random_student[feat_name])

                st.success("✅ Valores cargados de un estudiante aleatorio del dataset")
                st.rerun()

        with col_btn2:
            if st.button("🔄 Resetear Valores", help="Volver a valores por defecto (punto medio)"):
                if 'random_values' in st.session_state:
                    del st.session_state.random_values
                st.success("✅ Valores reseteados")
                st.rerun()

        st.markdown("---")

        crisp_inputs = {}

        # Inicializar random_values si no existe
        if 'random_values' not in st.session_state:
            st.session_state.random_values = {}

        cols = st.columns(len(feature_names))

        for idx, feat_name in enumerate(feature_names):
            with cols[idx]:
                fuzzy_var = fuzzy_vars[feat_name]

                # Usar valor aleatorio si existe, sino punto medio
                if feat_name in st.session_state.random_values:
                    default_val = st.session_state.random_values[feat_name]
                else:
                    default_val = (fuzzy_var.min_val + fuzzy_var.max_val) / 2

                crisp_inputs[feat_name] = st.slider(
                    feat_name.replace('_', ' ').title(),
                    min_value=float(fuzzy_var.min_val),
                    max_value=float(fuzzy_var.max_val),
                    value=float(default_val),
                    step=1.0 if fuzzy_var.max_val > 10 else 0.1,
                    key=f"slider_{feat_name}"
                )

        st.markdown("---")

        # Botón de inferencia
        if st.button("🚀 Predecir Rendimiento", type="primary", use_container_width=True):
            with st.spinner("Ejecutando inferencia difusa..."):

                mamdani = st.session_state.mamdani_system

                # Realizar inferencia
                result = mamdani.infer(crisp_inputs, 'rendimiento')

                # Mostrar resultado principal
                st.subheader("🎯 Resultado de la Predicción")

                crisp_output = result['crisp_output']
                classification = result['classification']

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Rendimiento Predicho", f"{crisp_output:.2f}")

                with col2:
                    st.metric("Clasificación", classification)

                with col3:
                    n_activated = len(result['activated_rules'])
                    # Mostrar advertencia si no se activó ninguna regla
                    if n_activated == 0:
                        st.metric("Reglas Activadas", f"0/{len(st.session_state.rules)}", delta="⚠️ Modo por defecto")
                    else:
                        st.metric("Reglas Activadas", f"{n_activated}/{len(st.session_state.rules)}")

                with col4:
                    # Comparar con promedio del dataset
                    df = st.session_state.data_loader.get_full_dataframe()
                    avg_rendimiento = df['rendimiento'].mean()
                    diff = crisp_output - avg_rendimiento
                    st.metric("vs Promedio", f"{diff:+.2f}", f"Prom: {avg_rendimiento:.2f}")

                st.markdown("---")

                # Mostrar explicación detallada
                ui.show_inference_explanation(result, crisp_inputs)

                st.markdown("---")

                # ===========================================================
                # NUEVA SECCIÓN: GRÁFICAS DE FUNCIONES DE MEMBRESÍA
                # ===========================================================

                st.subheader("📊 Gráficas de Funciones de Membresía")

                st.markdown("""
                Estas gráficas muestran cómo se fuzzifican tus valores de entrada.
                La línea vertical roja indica el valor que ingresaste.
                """)

                # Crear gráficas para cada variable de entrada
                n_vars = len(crisp_inputs)
                cols_per_row = 2
                n_rows = (n_vars + cols_per_row - 1) // cols_per_row

                for row_idx in range(n_rows):
                    cols = st.columns(cols_per_row)

                    for col_idx in range(cols_per_row):
                        var_idx = row_idx * cols_per_row + col_idx

                        if var_idx < n_vars:
                            var_name = list(crisp_inputs.keys())[var_idx]
                            var_value = crisp_inputs[var_name]
                            fuzzy_var = fuzzy_vars[var_name]

                            with cols[col_idx]:
                                # Crear gráfico de funciones de membresía
                                x_range = np.linspace(fuzzy_var.min_val, fuzzy_var.max_val, 500)

                                fig_mf = go.Figure()

                                # Graficar cada función de membresía
                                for mf_name, mf in fuzzy_var.membership_functions.items():
                                    y = mf.evaluate(x_range)
                                    fig_mf.add_trace(go.Scatter(
                                        x=x_range,
                                        y=y,
                                        mode='lines',
                                        name=mf_name,
                                        line=dict(width=2)
                                    ))

                                # Añadir línea vertical en el valor de entrada
                                fig_mf.add_vline(
                                    x=var_value,
                                    line_dash="dash",
                                    line_color="red",
                                    line_width=2,
                                    annotation_text=f"Valor: {var_value:.1f}",
                                    annotation_position="top"
                                )

                                # Sombrear área bajo las funciones en el punto
                                fuzzified = fuzzy_var.fuzzify(var_value)
                                for mf_name, degree in fuzzified.items():
                                    if degree > 0.01:
                                        fig_mf.add_annotation(
                                            x=var_value,
                                            y=degree,
                                            text=f"{mf_name}: {degree:.2f}",
                                            showarrow=True,
                                            arrowhead=2,
                                            arrowsize=1,
                                            arrowwidth=1.5,
                                            arrowcolor="red",
                                            ax=30,
                                            ay=-30
                                        )

                                fig_mf.update_layout(
                                    title=f"{var_name.replace('_', ' ').title()}",
                                    xaxis_title="Valor",
                                    yaxis_title="Grado μ",
                                    yaxis_range=[0, 1.1],
                                    height=300,
                                    showlegend=True,
                                    legend=dict(
                                        orientation="h",
                                        yanchor="bottom",
                                        y=-0.3,
                                        xanchor="center",
                                        x=0.5
                                    ),
                                    margin=dict(l=10, r=10, t=40, b=10)
                                )

                                st.plotly_chart(fig_mf, use_container_width=True, key=f"mf_{var_name}")

                st.markdown("---")

                # ===========================================================
                # NUEVA SECCIÓN: MAPA 3D DE CLUSTERS
                # ===========================================================

                st.subheader("🗺️ Mapa 3D de Clusters")

                st.markdown("""
                Este mapa muestra los clusters descubiertos en el espacio 3D de las variables más importantes.
                El punto **rojo** es tu entrada actual.
                """)

                # Seleccionar las 3 variables más relevantes para visualizar
                if len(feature_names) >= 3:
                    # Usar las primeras 3 variables (podrías hacerlo más sofisticado)
                    var_x = feature_names[0]
                    var_y = feature_names[1]
                    var_z = feature_names[2]

                    fcm = st.session_state.fcm_model
                    centroids = fcm.get_centroids()
                    cluster_labels = fcm.get_cluster_labels()

                    # Obtener índices de las variables
                    idx_x = feature_names.index(var_x)
                    idx_y = feature_names.index(var_y)
                    idx_z = feature_names.index(var_z)

                    # Crear gráfico 3D
                    fig_3d = go.Figure()

                    # Graficar puntos de datos coloreados por cluster
                    colors_cluster = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A']

                    for cluster_id in range(fcm.n_clusters):
                        mask = cluster_labels == cluster_id
                        fig_3d.add_trace(go.Scatter3d(
                            x=fcm.data[mask, idx_x],
                            y=fcm.data[mask, idx_y],
                            z=fcm.data[mask, idx_z],
                            mode='markers',
                            name=f'Cluster {cluster_id}',
                            marker=dict(
                                size=3,
                                color=colors_cluster[cluster_id % len(colors_cluster)],
                                opacity=0.5
                            )
                        ))

                    # Graficar centroides
                    fig_3d.add_trace(go.Scatter3d(
                        x=centroids[:, idx_x],
                        y=centroids[:, idx_y],
                        z=centroids[:, idx_z],
                        mode='markers',
                        name='Centroides',
                        marker=dict(
                            size=15,
                            color='yellow',
                            symbol='diamond',
                            line=dict(color='black', width=2)
                        )
                    ))

                    # Graficar punto de entrada del usuario
                    if var_x in crisp_inputs and var_y in crisp_inputs and var_z in crisp_inputs:
                        fig_3d.add_trace(go.Scatter3d(
                            x=[crisp_inputs[var_x]],
                            y=[crisp_inputs[var_y]],
                            z=[crisp_inputs[var_z]],
                            mode='markers',
                            name='Tu Entrada',
                            marker=dict(
                                size=12,
                                color='red',
                                symbol='cross',
                                line=dict(color='darkred', width=3)
                            )
                        ))

                    fig_3d.update_layout(
                        scene=dict(
                            xaxis_title=var_x.replace('_', ' ').title(),
                            yaxis_title=var_y.replace('_', ' ').title(),
                            zaxis_title=var_z.replace('_', ' ').title(),
                        ),
                        height=600,
                        showlegend=True
                    )

                    st.plotly_chart(fig_3d, use_container_width=True, key="cluster_3d_map")

                    st.info(f"""
                    **Cómo interpretar el mapa:**
                    - **Esferas pequeñas**: Estudiantes del dataset agrupados por color según su cluster
                    - **Diamantes amarillos**: Centroides (puntos promedio) de cada cluster
                    - **Cruz roja**: Tu entrada actual
                    - Si tu cruz está cerca de un centroide, perteneces más a ese cluster
                    """)
                else:
                    st.warning("Se necesitan al menos 3 variables para visualización 3D")

    # ===========================================================================
    # TAB 2: ARQUITECTURA DEL SISTEMA
    # ===========================================================================

    with tab2:
        ui.show_architecture_section()

    # ===========================================================================
    # TAB 3: CLUSTERING FCM
    # ===========================================================================

    with tab3:
        st.header("🔬 Análisis de Clustering FCM")

        fcm = st.session_state.fcm_model
        feature_names = st.session_state.feature_names

        # Mostrar información general
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Número de Clusters", fcm.n_clusters)

        with col2:
            st.metric("Parámetro m", fcm.m)

        with col3:
            st.metric("Iteraciones", fcm.n_iterations)

        st.markdown("---")

        # Centroides
        st.subheader("📊 Centroides de Clusters")

        centroids = fcm.get_centroids()
        centroids_df = pd.DataFrame(
            centroids,
            columns=feature_names,
            index=[f"Cluster {i}" for i in range(fcm.n_clusters)]
        )

        st.dataframe(centroids_df.style.highlight_max(axis=0, color='lightgreen')
                    .highlight_min(axis=0, color='lightcoral'),
                    use_container_width=True)

        st.markdown("---")

        # Estadísticas por cluster
        st.subheader("📈 Estadísticas por Cluster")

        cluster_stats = fcm.get_cluster_statistics()

        for stats in cluster_stats:
            with st.expander(f"Cluster {stats['cluster_id']} - {stats['size']} estudiantes ({stats['percentage']:.1f}%)"):
                st.markdown("**Valores del Centroide:**")

                for feat_name, centroid_val in zip(feature_names, stats['centroid']):
                    col1, col2 = st.columns([1, 3])

                    with col1:
                        st.write(f"**{feat_name}:**")

                    with col2:
                        st.progress(centroid_val / fuzzy_vars[feat_name].max_val)
                        st.write(f"{centroid_val:.2f}")

        st.markdown("---")

        # Visualización 2D
        if len(feature_names) >= 2:
            st.subheader("📊 Visualización 2D de Clusters")

            col1, col2 = st.columns(2)

            with col1:
                feat1 = st.selectbox("Feature X", feature_names, index=0)

            with col2:
                feat2 = st.selectbox("Feature Y", feature_names, index=1)

            feat1_idx = feature_names.index(feat1)
            feat2_idx = feature_names.index(feat2)

            cluster_labels = fcm.get_cluster_labels()

            # Crear gráfico
            fig = go.Figure()

            colors = px.colors.qualitative.Set3

            for i in range(fcm.n_clusters):
                mask = cluster_labels == i
                fig.add_trace(go.Scatter(
                    x=fcm.data[mask, feat1_idx],
                    y=fcm.data[mask, feat2_idx],
                    mode='markers',
                    name=f'Cluster {i}',
                    marker=dict(color=colors[i % len(colors)], size=6, opacity=0.6)
                ))

            # Añadir centroides
            fig.add_trace(go.Scatter(
                x=centroids[:, feat1_idx],
                y=centroids[:, feat2_idx],
                mode='markers',
                name='Centroides',
                marker=dict(
                    color='red',
                    size=20,
                    symbol='x',
                    line=dict(width=2, color='black')
                )
            ))

            fig.update_layout(
                title=f"Clusters en espacio {feat1} vs {feat2}",
                xaxis_title=feat1,
                yaxis_title=feat2,
                height=600
            )

            st.plotly_chart(fig, use_container_width=True)

    # ===========================================================================
    # TAB 4: REGLAS DIFUSAS
    # ===========================================================================

    with tab4:
        st.header("📝 Reglas Difusas Generadas Automáticamente")

        st.markdown("""
        Estas reglas fueron **extraídas automáticamente** desde los clusters
        descubiertos por FCM. **NO fueron escritas manualmente.**
        """)

        st.markdown("---")

        rules = st.session_state.rules

        st.subheader(f"Total de Reglas: {len(rules)}")

        # Agrupar reglas por tipo
        cluster_rules = [r for r in rules if r.weight != 1.0]
        extreme_rules = [r for r in rules if r.weight == 1.0 or r.weight == 0.9]

        # Reglas desde clusters
        st.markdown("### 🧠 Reglas desde Clustering FCM")

        for idx, rule in enumerate(cluster_rules, 1):
            with st.expander(f"Regla {idx}: {rule.consequent[1]} (peso: {rule.weight:.3f})"):
                st.code(str(rule))

                st.markdown("**Antecedentes:**")
                for var, fuzzy_set in rule.antecedents.items():
                    st.write(f"  • {var} = {fuzzy_set}")

                st.markdown(f"**Consecuente:** {rule.consequent[0]} = {rule.consequent[1]}")
                st.markdown(f"**Peso:** {rule.weight:.3f}")

        st.markdown("---")

        # Reglas de casos extremos
        st.markdown("### ⚡ Reglas de Casos Extremos")

        for idx, rule in enumerate(extreme_rules, 1):
            with st.expander(f"Regla Extrema {idx}: {rule.consequent[1]}"):
                st.code(str(rule))

        st.markdown("---")

        # ===========================================================================
        # NUEVA SECCIÓN: AÑADIR REGLAS MANUALMENTE
        # ===========================================================================

        st.markdown("### ➕ Añadir Nueva Regla Manualmente")

        st.warning("""
        ⚠️ **Nota Importante:** Las reglas personalizadas que añadas **solo duran mientras el programa esté ejecutándose**.
        Cuando cierres el programa, se borrarán automáticamente. Solo las reglas generadas automáticamente por FCM son permanentes.
        """)

        st.info("""
        **Crea reglas personalizadas complejas:**

        Puedes combinar múltiples variables con diferentes valores en una sola regla.

        **Ejemplos de reglas que puedes crear:**
        - IF **studytime**=`Bajo` AND **english**=`Alto` THEN rendimiento=`Medio`
        - IF **math**=`Alto` AND **science**=`Alto` THEN rendimiento=`Muy_Alto`
        - IF **attendance**=`Bajo` THEN rendimiento=`Bajo`
        - IF **studytime**=`Alto` AND **attendance**=`Alto` AND **english**=`Medio` THEN rendimiento=`Alto`

        **Instrucciones:**
        1. Marca las variables que quieres incluir (checkbox ✓)
        2. Los selectores de valor siempre están visibles - se habilitan al marcar el checkbox
        3. Define el resultado esperado (THEN)
        4. Ajusta la confianza (0.1 a 1.0)
        5. Revisa la vista previa
        6. Clic en el botón al final para añadir
        """)

        # Ejemplo expandible
        with st.expander("📖 Ver tutorial paso a paso"):
            st.markdown("""
            **Ejemplo: Crear la regla "Si estudia poco pero saca buenas notas en inglés, tendrá rendimiento medio"**

            1. **Paso 1 - Definir condiciones:**
               - Verás todos los selectores siempre visibles (grises/deshabilitados)
               - ✓ Marca el checkbox de `studytime`
                 → El selector se habilita
                 → Selecciona `Bajo`
               - ✓ Marca el checkbox de `english`
                 → El selector se habilita
                 → Selecciona `Alto`
               - Las demás variables las dejas SIN marcar (selectores quedarán grises)

            2. **Paso 2 - Definir resultado:**
               - "Entonces el rendimiento será:" → Selecciona `Medio`
               - "Confianza en la regla:" → Ajusta slider a `0.7` (70%)

            3. **Vista Previa:**
               - Verás: IF Studytime = Bajo AND English = Alto THEN Rendimiento = Medio
               - Confianza: 0.7 (70%)

            4. **Añadir al sistema:**
               - Scroll hasta el final del formulario
               - Clic en "✅ AÑADIR REGLA AL SISTEMA" (botón grande azul)
               - 🎉 Verás animación de éxito
               - ¡La regla está activa hasta que cierres el programa!
            """)

        with st.form("add_rule_form"):
            st.markdown("#### 📋 Paso 1: Definir Condiciones (IF...)")

            # Crear campos para antecedentes
            feature_names = st.session_state.feature_names
            fuzzy_vars = st.session_state.fuzzy_variables

            antecedents = {}

            st.markdown("**Marca las variables a incluir y elige su valor:**")
            st.markdown("---")

            # Crear una tabla más clara donde TODO está visible
            for feat_name in feature_names:
                col1, col2, col3 = st.columns([1, 3, 3])

                with col1:
                    use_var = st.checkbox(
                        "✓",
                        key=f"use_{feat_name}",
                        help=f"Incluir {feat_name} en la regla"
                    )

                with col2:
                    st.markdown(f"**{feat_name.replace('_', ' ').title()}**")

                with col3:
                    # SIEMPRE mostrar el selector, esté o no marcado
                    fuzzy_var = fuzzy_vars[feat_name]
                    available_sets = list(fuzzy_var.membership_functions.keys())

                    selected_set = st.selectbox(
                        "Valor:",
                        available_sets,
                        key=f"set_{feat_name}",
                        disabled=not use_var,  # Deshabilitado si no está marcado
                        help="Marca el checkbox ✓ para habilitar"
                    )

                    # Solo añadir a antecedents si está marcado
                    if use_var and selected_set:
                        antecedents[feat_name] = selected_set

                st.markdown("---")

            st.markdown("---")

            st.markdown("#### 🎯 Paso 2: Definir Resultado (THEN...)")

            output_var = fuzzy_vars['rendimiento']
            output_sets = list(output_var.membership_functions.keys())

            col1, col2 = st.columns(2)

            with col1:
                consequent_set = st.selectbox(
                    "Entonces el rendimiento será:",
                    output_sets,
                    key="consequent_set"
                )

            with col2:
                weight = st.slider(
                    "Confianza en la regla:",
                    min_value=0.1,
                    max_value=1.0,
                    value=0.8,
                    step=0.1,
                    help="1.0 = máxima confianza, 0.1 = baja confianza"
                )

            st.markdown("---")

            # Vista previa de la regla MÁS PROMINENTE
            st.markdown("---")
            st.markdown("#### 👁️ Vista Previa de la Regla")

            if antecedents:
                # Mostrar en formato legible
                st.success("**Regla que se va a añadir:**")

                # Construir la regla en partes
                antecedent_parts = [f"**{var.replace('_', ' ').title()}** = `{fuzzy_set}`"
                                   for var, fuzzy_set in antecedents.items()]

                st.markdown(f"**IF** {' **AND** '.join(antecedent_parts)}")
                st.markdown(f"**THEN Rendimiento** = `{consequent_set}`")
                st.markdown(f"**Confianza:** {weight:.1f} ({int(weight*100)}%)")

                # También mostrar en formato código
                rule_preview = f"IF {' AND '.join([f'{var}={fuzzy_set}' for var, fuzzy_set in antecedents.items()])} THEN rendimiento={consequent_set} (weight={weight:.2f})"
                with st.expander("Ver en formato código"):
                    st.code(rule_preview)
            else:
                st.warning("⚠️ No has seleccionado ninguna condición. Marca al menos un checkbox ✓ en el Paso 1.")

            # Botones AL FINAL
            st.markdown("---")
            st.markdown("---")

            col1, col2 = st.columns(2)

            with col1:
                preview_btn = st.form_submit_button(
                    "👁️ PREVISUALIZAR REGLA",
                    use_container_width=True
                )

            with col2:
                submitted = st.form_submit_button(
                    "✅ AÑADIR REGLA AL SISTEMA",
                    type="primary",
                    use_container_width=True
                )

        # Procesar PREVISUALIZAR
        if preview_btn:
            if not antecedents:
                st.warning("⚠️ No has seleccionado ninguna condición. Marca al menos un checkbox ✓ para previsualizar.")
            else:
                st.markdown("---")
                st.markdown("### 👁️ Previsualización de la Regla")

                # Importar FuzzyRule
                from rule_generator import FuzzyRule

                # Crear regla temporal
                temp_rule = FuzzyRule(
                    antecedents=antecedents,
                    consequent=('rendimiento', consequent_set),
                    weight=weight
                )

                st.success("**Regla creada (no guardada aún):**")
                st.code(str(temp_rule))

                # Simular evaluación con valores de ejemplo
                st.markdown("#### 🧪 Simulación de Activación")

                st.info("""
                **¿Cuándo se activaría esta regla?**

                Esta regla se activará cuando las condiciones que definiste se cumplan.
                El **grado de activación** depende de qué tan bien coincidan los valores de entrada.
                """)

                # Mostrar tabla de ejemplos
                st.markdown("**Ejemplos de activación:**")

                examples = []

                # Generar ejemplos que activan la regla
                fuzzy_vars = st.session_state.fuzzy_variables

                # Ejemplo 1: Valores que activan fuertemente
                example_strong = {}
                for var, fuzzy_set in antecedents.items():
                    fuzzy_var = fuzzy_vars[var]
                    # Buscar el valor del pico de la función de membresía
                    mf = fuzzy_var.membership_functions[fuzzy_set]
                    if hasattr(mf, 'params'):
                        if 'b' in mf.params:  # Triangular o Trapezoidal
                            example_strong[var] = mf.params['b']
                        elif 'a' in mf.params:
                            example_strong[var] = mf.params['a']

                # Ejemplo 2: Valores que activan medianamente
                example_medium = {}
                for var, fuzzy_set in antecedents.items():
                    fuzzy_var = fuzzy_vars[var]
                    mf = fuzzy_var.membership_functions[fuzzy_set]
                    if hasattr(mf, 'params'):
                        if 'a' in mf.params and 'b' in mf.params:
                            example_medium[var] = (mf.params['a'] + mf.params['b']) / 2

                # Crear tabla
                if example_strong:
                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**✅ Activación FUERTE (α ≈ 1.0)**")
                        for var, val in example_strong.items():
                            st.write(f"- {var} = {val:.1f}")

                    with col2:
                        if example_medium:
                            st.markdown("**⚡ Activación MEDIA (α ≈ 0.5)**")
                            for var, val in example_medium.items():
                                st.write(f"- {var} = {val:.1f}")

                st.markdown("**Consecuencia:**")
                st.write(f"→ Si esta regla se activa, contribuirá a que el rendimiento sea **{consequent_set}**")
                st.write(f"→ Con una confianza/peso de **{weight:.1f}** ({int(weight*100)}%)")

                st.info("💡 Si estás satisfecho con la regla, haz clic en '✅ AÑADIR REGLA AL SISTEMA' para guardarla.")

        # Procesar AÑADIR
        if submitted:
            if not antecedents:
                st.error("❌ **Error:** Debes seleccionar al menos una condición para los antecedentes.")
                st.info("💡 Marca el checkbox ✓ de al menos una variable en el Paso 1.")
            else:
                # Importar FuzzyRule
                from rule_generator import FuzzyRule

                # Crear nueva regla
                new_rule = FuzzyRule(
                    antecedents=antecedents,
                    consequent=('rendimiento', consequent_set),
                    weight=weight
                )

                # Añadir al sistema Mamdani
                mamdani = st.session_state.mamdani_system
                mamdani.add_rule(new_rule)

                # Añadir a la lista de reglas en session state
                st.session_state.rules.append(new_rule)

                # Feedback de éxito MÁS CLARO
                st.success(f"""
                ✅ **¡Regla añadida exitosamente!**

                Total de reglas en el sistema: **{len(st.session_state.rules)}**
                """)

                # Mostrar la regla añadida
                st.info(f"""
                **Regla añadida:**

                IF {' AND '.join([f'{var}={fuzzy_set}' for var, fuzzy_set in antecedents.items()])}
                THEN rendimiento={consequent_set}
                (Confianza: {weight:.1f})
                """)

                st.balloons()  # Animación de celebración

                st.info("💡 **Próximo paso:** Ve a la pestaña '🎯 Predicción' y haz clic en '🚀 Predecir Rendimiento' para ver tu regla en acción.")

        st.markdown("---")

        # Opción para eliminar reglas
        st.markdown("### 🗑️ Gestionar Reglas Existentes")

        st.info("""
        Aquí puedes ver todas las reglas activas en el sistema y eliminar las que no necesites.

        **Nota:** Las reglas marcadas como 👤 Manual se borrarán automáticamente al cerrar el programa.
        Las reglas 🤖 Auto son permanentes (generadas por FCM).
        """)

        # Mostrar estadísticas
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Reglas", len(rules))

        with col2:
            # Estimar reglas automáticas vs manuales
            # Las reglas de casos extremos tienen weight 1.0, 0.9, 0.8, 0.7, 0.5
            # Las de clusters tienen weights variables
            extreme_count = sum(1 for r in rules if r.weight in [1.0, 0.9, 0.8, 0.7, 0.5])
            st.metric("Reglas Automáticas", extreme_count)

        with col3:
            manual_count = len(rules) - extreme_count
            st.metric("Reglas Manuales", manual_count)

        st.markdown("---")

        if len(rules) > 0:
            st.markdown("**Selecciona una regla para ver detalles o eliminarla:**")

            # Crear lista más descriptiva
            rule_descriptions = []
            for idx, rule in enumerate(rules):
                rule_type = "🤖 Auto" if rule.weight in [1.0, 0.9, 0.8, 0.7, 0.5] else "👤 Manual"
                description = f"{rule_type} | Regla {idx+1}: {str(rule)[:70]}..."
                rule_descriptions.append(description)

            selected_idx = st.selectbox(
                "Reglas disponibles:",
                range(len(rules)),
                format_func=lambda x: rule_descriptions[x]
            )

            # Mostrar detalles de la regla seleccionada
            selected_rule = rules[selected_idx]

            col1, col2 = st.columns([2, 1])

            with col1:
                st.markdown("**Detalles de la regla seleccionada:**")
                st.code(str(selected_rule))

                st.markdown("**Condiciones (IF):**")
                for var, fuzzy_set in selected_rule.antecedents.items():
                    st.write(f"- {var} = {fuzzy_set}")

                st.markdown(f"**Resultado (THEN):** {selected_rule.consequent[0]} = {selected_rule.consequent[1]}")
                st.markdown(f"**Confianza:** {selected_rule.weight:.2f} ({int(selected_rule.weight*100)}%)")

            with col2:
                st.markdown("**Acciones:**")

                if st.button("🗑️ Eliminar Esta Regla", type="secondary", use_container_width=True):
                    # Eliminar del sistema Mamdani y de la lista
                    mamdani = st.session_state.mamdani_system

                    if hasattr(mamdani, 'rules') and selected_idx < len(mamdani.rules):
                        deleted_rule = mamdani.rules.pop(selected_idx)
                        st.session_state.rules.pop(selected_idx)

                        st.success(f"✅ Regla eliminada correctamente")
                        st.info(f"Reglas restantes: {len(st.session_state.rules)}")
                        st.rerun()
                    else:
                        st.error("Error al eliminar la regla.")
        else:
            st.warning("No hay reglas en el sistema.")

    # ===========================================================================
    # TAB 5: FUNCIONES DE PERTENENCIA
    # ===========================================================================

    with tab5:
        st.header("📈 Funciones de Pertenencia")

        st.markdown("""
        Estas funciones fueron **generadas automáticamente** desde los centroides
        de FCM. Los parámetros (a, b, c, d) se calcularon desde los datos reales.
        """)

        st.markdown("---")

        fuzzy_vars = st.session_state.fuzzy_variables

        # Selector de variable
        var_names = list(fuzzy_vars.keys())
        selected_var_name = st.selectbox("Selecciona Variable", var_names)

        selected_var = fuzzy_vars[selected_var_name]

        st.subheader(f"Funciones de Pertenencia: {selected_var_name}")

        # Graficar funciones
        x_range = np.linspace(selected_var.min_val, selected_var.max_val, 1000)

        fig = go.Figure()

        for mf_name, mf in selected_var.membership_functions.items():
            y = mf.evaluate(x_range)
            fig.add_trace(go.Scatter(
                x=x_range,
                y=y,
                mode='lines',
                name=mf_name,
                line=dict(width=3)
            ))

        fig.update_layout(
            title=f"Funciones de Pertenencia: {selected_var_name}",
            xaxis_title="Valor",
            yaxis_title="Grado de Pertenencia μ",
            yaxis_range=[0, 1.1],
            height=500
        )

        st.plotly_chart(fig, use_container_width=True)

        # Mostrar parámetros
        st.markdown("### 🔍 Parámetros de las Funciones")

        for mf_name, mf in selected_var.membership_functions.items():
            with st.expander(f"{mf_name}: {type(mf).__name__}"):
                st.json(mf.params)

        st.markdown("---")

        # ===========================================================================
        # NUEVA SECCIÓN: EXPLICACIÓN MATEMÁTICA
        # ===========================================================================

        st.markdown("### 🧮 ¿Cómo se Generan Estas Funciones?")

        with st.expander("📐 Ver Explicación Matemática Completa", expanded=False):
            st.markdown("""
            ## 🎯 Proceso de Generación Automática

            Las funciones de membresía **NO son arbitrarias**. Se calculan automáticamente
            desde los **centroides descubiertos por FCM** en tus datos reales.

            ---

            ### 📊 Paso 1: Obtener Centroides de FCM

            El algoritmo FCM agrupa a los estudiantes en clusters y calcula el **centroide**
            (punto promedio) de cada cluster.
            """)

            # Mostrar centroides reales
            fcm = st.session_state.fcm_model
            centroids = fcm.get_centroids()
            feature_names = st.session_state.feature_names

            st.markdown(f"**Centroides descubiertos en tu dataset para '{selected_var_name}':**")

            # Obtener índice de la variable seleccionada
            if selected_var_name in feature_names:
                var_idx = feature_names.index(selected_var_name)
                centroid_values = centroids[:, var_idx]

                # Ordenar centroides
                sorted_centroids = sorted(centroid_values)

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**Valores de centroides:**")
                    for i, val in enumerate(sorted_centroids):
                        st.write(f"- Cluster {i}: **{val:.2f}**")

                with col2:
                    st.markdown("**Interpretación:**")
                    if len(sorted_centroids) >= 3:
                        st.write(f"- 🔵 **Bajo**: alrededor de {sorted_centroids[0]:.2f}")
                        st.write(f"- 🟡 **Medio**: alrededor de {sorted_centroids[1]:.2f}")
                        st.write(f"- 🔴 **Alto**: alrededor de {sorted_centroids[-1]:.2f}")

            st.markdown("---")

            st.markdown("""
            ### 📐 Paso 2: Calcular Puntos Intermedios

            Para crear las funciones de membresía, calculamos **puntos intermedios**
            entre los centroides:
            """)

            st.code("""
# Ejemplo con 3 clusters (Bajo, Medio, Alto)
c_bajo = centroides[0]   # Ej: 30
c_medio = centroides[1]  # Ej: 60
c_alto = centroides[2]   # Ej: 85

# Calcular puntos intermedios
punto_medio_bajo_medio = (c_bajo + c_medio) / 2    # Ej: (30+60)/2 = 45
punto_medio_medio_alto = (c_medio + c_alto) / 2    # Ej: (60+85)/2 = 72.5
            """, language="python")

            # Calcular con datos reales
            if selected_var_name in feature_names and len(sorted_centroids) >= 3:
                c_bajo = sorted_centroids[0]
                c_medio = sorted_centroids[1]
                c_alto = sorted_centroids[-1]

                punto_bajo_medio = (c_bajo + c_medio) / 2
                punto_medio_alto = (c_medio + c_alto) / 2

                st.success(f"""
                **Cálculos con tus datos reales:**

                - Centroide Bajo: `{c_bajo:.2f}`
                - Centroide Medio: `{c_medio:.2f}`
                - Centroide Alto: `{c_alto:.2f}`

                - Punto intermedio Bajo-Medio: `({c_bajo:.2f} + {c_medio:.2f}) / 2 = {punto_bajo_medio:.2f}`
                - Punto intermedio Medio-Alto: `({c_medio:.2f} + {c_alto:.2f}) / 2 = {punto_medio_alto:.2f}`
                """)

            st.markdown("---")

            st.markdown("""
            ### 📊 Paso 3: Crear Funciones de Membresía

            Usamos dos tipos de funciones:

            #### 🔺 Función Triangular (para conjuntos intermedios)

            **Fórmula matemática:**
            """)

            st.latex(r"""
            \mu_{triangular}(x; a, b, c) = \begin{cases}
            0 & \text{si } x \leq a \\
            \frac{x - a}{b - a} & \text{si } a < x \leq b \\
            \frac{c - x}{c - b} & \text{si } b < x \leq c \\
            0 & \text{si } x > c
            \end{cases}
            """)

            st.markdown("""
            Donde:
            - `a` = inicio (pendiente sube desde 0)
            - `b` = pico (μ = 1.0)
            - `c` = fin (pendiente baja a 0)
            """)

            st.code("""
# Ejemplo: Función "Medio"
a = punto_medio_bajo_medio  # 45
b = c_medio                 # 60 (pico en el centroide)
c = punto_medio_medio_alto  # 72.5

# Evaluación
μ(50) = (50 - 45)/(60 - 45) = 5/15 = 0.33
μ(60) = 1.0  (está en el pico)
μ(70) = (72.5 - 70)/(72.5 - 60) = 2.5/12.5 = 0.20
            """, language="python")

            if selected_var_name in feature_names and len(sorted_centroids) >= 3:
                st.success(f"""
                **Función "Medio" con tus datos:**

                - a = {punto_bajo_medio:.2f} (punto intermedio Bajo-Medio)
                - b = {c_medio:.2f} (centroide Medio)
                - c = {punto_medio_alto:.2f} (punto intermedio Medio-Alto)
                """)

            st.markdown("---")

            st.markdown("""
            #### 🏔️ Función Trapezoidal (para extremos: Bajo y Alto)

            **Fórmula matemática:**
            """)

            st.latex(r"""
            \mu_{trapezoidal}(x; a, b, c, d) = \begin{cases}
            0 & \text{si } x \leq a \\
            \frac{x - a}{b - a} & \text{si } a < x \leq b \\
            1 & \text{si } b < x \leq c \\
            \frac{d - x}{d - c} & \text{si } c < x \leq d \\
            0 & \text{si } x > d
            \end{cases}
            """)

            st.markdown("""
            Donde:
            - `a` = inicio
            - `b` = inicio de la meseta (μ = 1.0)
            - `c` = fin de la meseta (μ = 1.0)
            - `d` = fin

            **Para "Bajo":** Meseta al inicio (valores muy bajos tienen μ=1.0)
            **Para "Alto":** Meseta al final (valores muy altos tienen μ=1.0)
            """)

            st.code("""
# Función "Bajo" (meseta al inicio)
min_global = datos.min()  # Ej: 0
max_global = datos.max()  # Ej: 100

a = min_global              # 0
b = min_global              # 0 (meseta desde el inicio)
c = c_bajo                  # 30 (centroide Bajo)
d = punto_medio_bajo_medio  # 45

# Función "Alto" (meseta al final)
a = punto_medio_medio_alto  # 72.5
b = c_alto                  # 85 (centroide Alto)
c = max_global              # 100
d = max_global              # 100 (meseta hasta el final)
            """, language="python")

            if selected_var_name in feature_names and len(sorted_centroids) >= 3:
                st.success(f"""
                **Funciones "Bajo" y "Alto" con tus datos:**

                **Función "Bajo":**
                - a = {selected_var.min_val:.2f} (mínimo del dataset)
                - b = {selected_var.min_val:.2f} (meseta desde el inicio)
                - c = {c_bajo:.2f} (centroide Bajo)
                - d = {punto_bajo_medio:.2f} (punto intermedio)

                **Función "Alto":**
                - a = {punto_medio_alto:.2f} (punto intermedio)
                - b = {c_alto:.2f} (centroide Alto)
                - c = {selected_var.max_val:.2f} (máximo del dataset)
                - d = {selected_var.max_val:.2f} (meseta hasta el final)
                """)

            st.markdown("---")

            st.markdown("""
            ### 🎨 Paso 4: Visualización del Proceso

            Aquí puedes ver cómo los centroides (puntos rojos) definen las funciones:
            """)

            # Crear gráfico explicativo
            fig_explain = go.Figure()

            # Graficar funciones de membresía
            for mf_name, mf in selected_var.membership_functions.items():
                y = mf.evaluate(x_range)
                fig_explain.add_trace(go.Scatter(
                    x=x_range,
                    y=y,
                    mode='lines',
                    name=f'μ {mf_name}',
                    line=dict(width=3)
                ))

            # Añadir centroides como puntos
            if selected_var_name in feature_names:
                for i, centroid_val in enumerate(sorted_centroids):
                    fig_explain.add_trace(go.Scatter(
                        x=[centroid_val],
                        y=[1.0],
                        mode='markers',
                        name=f'Centroide {i}',
                        marker=dict(
                            size=15,
                            color='red',
                            symbol='diamond',
                            line=dict(color='darkred', width=2)
                        )
                    ))

                    # Línea vertical en cada centroide
                    fig_explain.add_vline(
                        x=centroid_val,
                        line_dash="dot",
                        line_color="red",
                        annotation_text=f"C{i}: {centroid_val:.1f}",
                        annotation_position="top"
                    )

            fig_explain.update_layout(
                title=f"Generación de Funciones desde Centroides: {selected_var_name}",
                xaxis_title="Valor",
                yaxis_title="Grado de Pertenencia μ",
                yaxis_range=[0, 1.1],
                height=500,
                showlegend=True
            )

            st.plotly_chart(fig_explain, use_container_width=True)

            st.info("""
            **Leyenda del gráfico:**
            - 📈 **Líneas de colores**: Funciones de membresía generadas
            - 💎 **Diamantes rojos**: Centroides descubiertos por FCM
            - 📏 **Líneas punteadas rojas**: Ubicación exacta de cada centroide

            **Conclusión:** Las funciones están **centradas en los centroides** descubiertos
            automáticamente en tus datos. No son valores arbitrarios, sino patrones reales
            encontrados en el dataset de estudiantes.
            """)

            st.markdown("---")

            st.markdown("""
            ### 📚 Resumen del Proceso

            1. **FCM analiza datos** → Descubre 3 clusters de estudiantes
            2. **Calcula centroides** → Obtiene valores promedio de cada cluster
            3. **Ordena centroides** → Bajo < Medio < Alto
            4. **Calcula puntos intermedios** → Entre cada par de centroides
            5. **Genera funciones:**
               - **Bajo**: Trapezoidal (meseta al inicio)
               - **Medio**: Triangular (pico en centroide medio)
               - **Alto**: Trapezoidal (meseta al final)
            6. **Resultado**: Funciones de membresía que representan patrones reales

            **Ventaja clave:** Las funciones se adaptan automáticamente a TUS datos,
            no son valores fijos predefinidos. Si tus datos cambian, las funciones
            se regeneran para reflejar los nuevos patrones.
            """)

            st.success("""
            ✅ **Por eso este sistema es "híbrido":**

            - 🧠 **Aprendizaje** (FCM): Descubre patrones automáticamente
            - 🎯 **Razonamiento** (Mamdani): Usa esos patrones para predecir

            ¡Las funciones son el puente entre ambos!
            """)

    # ===========================================================================
    # TAB 6: DATASET COMPLETO
    # ===========================================================================

    with tab6:
        st.header("📁 Exploración del Dataset Completo")

        st.markdown("""
        Esta sección te permite explorar en profundidad el dataset de estudiantes,
        incluyendo estadísticas descriptivas, correlaciones y visualizaciones.
        """)

        st.markdown("---")

        # Obtener el dataset completo
        df = st.session_state.data_loader.get_full_dataframe()
        feature_names = st.session_state.feature_names

        # ===========================================================================
        # SECCIÓN 1: RESUMEN DEL DATASET
        # ===========================================================================

        st.subheader("📊 Resumen General")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Estudiantes", len(df))

        with col2:
            st.metric("Variables", len(df.columns))

        with col3:
            avg_rendimiento = df['rendimiento'].mean()
            st.metric("Rendimiento Promedio", f"{avg_rendimiento:.2f}")

        with col4:
            std_rendimiento = df['rendimiento'].std()
            st.metric("Desv. Estándar", f"{std_rendimiento:.2f}")

        st.markdown("---")

        # ===========================================================================
        # SECCIÓN 2: VISTA DE DATOS
        # ===========================================================================

        st.subheader("🔍 Vista del Dataset")

        # Opciones de filtrado
        col1, col2 = st.columns(2)

        with col1:
            n_rows = st.slider(
                "Número de filas a mostrar:",
                min_value=5,
                max_value=len(df),
                value=min(20, len(df)),
                step=5
            )

        with col2:
            show_all_cols = st.checkbox("Mostrar todas las columnas", value=True)

        # Seleccionar columnas a mostrar
        if show_all_cols:
            cols_to_show = df.columns.tolist()
        else:
            cols_to_show = st.multiselect(
                "Selecciona columnas:",
                df.columns.tolist(),
                default=feature_names + ['rendimiento']
            )

        # Mostrar tabla
        if cols_to_show:
            st.dataframe(
                df[cols_to_show].head(n_rows).style.highlight_max(axis=0, color='lightgreen')
                .highlight_min(axis=0, color='lightcoral'),
                use_container_width=True,
                height=400
            )
        else:
            st.warning("Selecciona al menos una columna para mostrar")

        st.markdown("---")

        # ===========================================================================
        # SECCIÓN 3: ESTADÍSTICAS DESCRIPTIVAS
        # ===========================================================================

        st.subheader("📈 Estadísticas Descriptivas")

        # Calcular estadísticas
        stats_df = df[feature_names + ['rendimiento']].describe().T

        # Añadir columnas adicionales
        stats_df['mediana'] = df[feature_names + ['rendimiento']].median()
        stats_df['moda'] = df[feature_names + ['rendimiento']].mode().iloc[0]

        # Reorganizar columnas
        stats_df = stats_df[['count', 'mean', 'mediana', 'moda', 'std', 'min', '25%', '50%', '75%', 'max']]

        # Renombrar columnas
        stats_df.columns = ['Conteo', 'Media', 'Mediana', 'Moda', 'Desv.Est', 'Mínimo', 'Q1', 'Q2', 'Q3', 'Máximo']

        st.dataframe(
            stats_df.style.format("{:.2f}")
            .background_gradient(cmap='YlOrRd', subset=['Media', 'Mediana'])
            .background_gradient(cmap='Blues', subset=['Desv.Est']),
            use_container_width=True
        )

        # Descargar estadísticas
        csv = stats_df.to_csv(index=True)
        st.download_button(
            label="📥 Descargar Estadísticas (CSV)",
            data=csv,
            file_name="estadisticas_dataset.csv",
            mime="text/csv"
        )

        st.markdown("---")

        # ===========================================================================
        # SECCIÓN 4: MATRIZ DE CORRELACIÓN
        # ===========================================================================

        st.subheader("🔗 Matriz de Correlación")

        st.markdown("""
        La matriz de correlación muestra cómo se relacionan las variables entre sí.
        Valores cercanos a **+1** indican correlación positiva fuerte,
        valores cercanos a **-1** indican correlación negativa fuerte.
        """)

        # Calcular matriz de correlación
        corr_matrix = df[feature_names + ['rendimiento']].corr()

        # Crear heatmap
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values,
            texttemplate='%{text:.2f}',
            textfont={"size": 10},
            colorbar=dict(title="Correlación")
        ))

        fig_corr.update_layout(
            title="Matriz de Correlación entre Variables",
            xaxis_title="Variables",
            yaxis_title="Variables",
            height=600,
            width=800
        )

        st.plotly_chart(fig_corr, use_container_width=True)

        # Mostrar correlaciones más fuertes con rendimiento
        st.markdown("#### 🎯 Variables más correlacionadas con Rendimiento")

        rendimiento_corr = corr_matrix['rendimiento'].drop('rendimiento').sort_values(ascending=False)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Top 3 Correlaciones Positivas:**")
            for var, corr in rendimiento_corr.head(3).items():
                st.write(f"- **{var}**: {corr:.3f}")

        with col2:
            st.markdown("**Top 3 Correlaciones Negativas:**")
            for var, corr in rendimiento_corr.tail(3).items():
                st.write(f"- **{var}**: {corr:.3f}")

        st.markdown("---")

        # ===========================================================================
        # SECCIÓN 5: DISTRIBUCIONES DE VARIABLES
        # ===========================================================================

        st.subheader("📊 Distribuciones de Variables")

        st.markdown("Histogramas mostrando la distribución de cada variable en el dataset.")

        # Crear histogramas
        n_vars = len(feature_names) + 1  # +1 para rendimiento
        all_vars = feature_names + ['rendimiento']
        cols_per_row = 3
        n_rows = (n_vars + cols_per_row - 1) // cols_per_row

        for row_idx in range(n_rows):
            cols = st.columns(cols_per_row)

            for col_idx in range(cols_per_row):
                var_idx = row_idx * cols_per_row + col_idx

                if var_idx < n_vars:
                    var_name = all_vars[var_idx]

                    with cols[col_idx]:
                        fig_hist = go.Figure()

                        fig_hist.add_trace(go.Histogram(
                            x=df[var_name],
                            name=var_name,
                            nbinsx=20,
                            marker_color='steelblue',
                            opacity=0.7
                        ))

                        # Añadir línea vertical en la media
                        mean_val = df[var_name].mean()
                        fig_hist.add_vline(
                            x=mean_val,
                            line_dash="dash",
                            line_color="red",
                            annotation_text=f"Media: {mean_val:.1f}",
                            annotation_position="top right"
                        )

                        fig_hist.update_layout(
                            title=var_name.replace('_', ' ').title(),
                            xaxis_title="Valor",
                            yaxis_title="Frecuencia",
                            height=300,
                            showlegend=False,
                            margin=dict(l=10, r=10, t=40, b=10)
                        )

                        st.plotly_chart(fig_hist, use_container_width=True, key=f"hist_{var_name}")

        st.markdown("---")

        # ===========================================================================
        # SECCIÓN 6: BOX PLOTS (DETECCIÓN DE OUTLIERS)
        # ===========================================================================

        st.subheader("📦 Box Plots - Detección de Valores Atípicos")

        st.markdown("""
        Los box plots muestran la distribución de los datos y permiten identificar valores atípicos (outliers).
        Los puntos fuera de los "bigotes" son posibles outliers.
        """)

        # Selector de variables para box plot
        selected_vars_box = st.multiselect(
            "Selecciona variables para visualizar:",
            all_vars,
            default=feature_names[:3]
        )

        if selected_vars_box:
            fig_box = go.Figure()

            for var in selected_vars_box:
                fig_box.add_trace(go.Box(
                    y=df[var],
                    name=var.replace('_', ' ').title(),
                    boxmean='sd'  # Mostrar media y desviación estándar
                ))

            fig_box.update_layout(
                title="Distribución de Variables (Box Plot)",
                yaxis_title="Valor",
                height=500,
                showlegend=True
            )

            st.plotly_chart(fig_box, use_container_width=True)
        else:
            st.info("Selecciona al menos una variable para visualizar el box plot")

        st.markdown("---")

        # ===========================================================================
        # SECCIÓN 7: SCATTER PLOTS (RELACIONES ENTRE VARIABLES)
        # ===========================================================================

        st.subheader("🔍 Scatter Plots - Relaciones entre Variables")

        st.markdown("Explora la relación entre dos variables.")

        col1, col2, col3 = st.columns(3)

        with col1:
            var_x = st.selectbox("Variable X:", all_vars, index=0, key="scatter_x")

        with col2:
            var_y = st.selectbox("Variable Y:", all_vars, index=len(all_vars)-1, key="scatter_y")

        with col3:
            color_by_cluster = st.checkbox("Colorear por Cluster", value=True)

        # Crear scatter plot
        fig_scatter = go.Figure()

        if color_by_cluster:
            # Obtener etiquetas de cluster
            fcm = st.session_state.fcm_model
            cluster_labels = fcm.get_cluster_labels()
            colors_cluster = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A']

            for cluster_id in range(fcm.n_clusters):
                mask = cluster_labels == cluster_id

                # Solo graficar si ambas variables están en el dataset usado para clustering
                if var_x in feature_names and var_y in feature_names:
                    idx_x = feature_names.index(var_x)
                    idx_y = feature_names.index(var_y)

                    fig_scatter.add_trace(go.Scatter(
                        x=fcm.data[mask, idx_x],
                        y=fcm.data[mask, idx_y],
                        mode='markers',
                        name=f'Cluster {cluster_id}',
                        marker=dict(
                            size=8,
                            color=colors_cluster[cluster_id % len(colors_cluster)],
                            opacity=0.6
                        )
                    ))
                else:
                    # Si alguna variable no está en features de clustering, usar df completo
                    fig_scatter.add_trace(go.Scatter(
                        x=df[var_x][cluster_labels == cluster_id],
                        y=df[var_y][cluster_labels == cluster_id],
                        mode='markers',
                        name=f'Cluster {cluster_id}',
                        marker=dict(
                            size=8,
                            color=colors_cluster[cluster_id % len(colors_cluster)],
                            opacity=0.6
                        )
                    ))
        else:
            # Scatter plot simple
            fig_scatter.add_trace(go.Scatter(
                x=df[var_x],
                y=df[var_y],
                mode='markers',
                marker=dict(
                    size=8,
                    color='steelblue',
                    opacity=0.6
                )
            ))

        # Añadir línea de tendencia
        if st.checkbox("Mostrar línea de tendencia", value=False):
            from scipy import stats
            slope, intercept, r_value, p_value, std_err = stats.linregress(df[var_x], df[var_y])
            line_x = np.array([df[var_x].min(), df[var_x].max()])
            line_y = slope * line_x + intercept

            fig_scatter.add_trace(go.Scatter(
                x=line_x,
                y=line_y,
                mode='lines',
                name=f'Tendencia (R²={r_value**2:.3f})',
                line=dict(color='red', width=2, dash='dash')
            ))

        fig_scatter.update_layout(
            title=f"Relación entre {var_x} y {var_y}",
            xaxis_title=var_x.replace('_', ' ').title(),
            yaxis_title=var_y.replace('_', ' ').title(),
            height=500,
            showlegend=True
        )

        st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown("---")

        # ===========================================================================
        # SECCIÓN 8: DESCARGAR DATASET
        # ===========================================================================

        st.subheader("💾 Descargar Dataset")

        col1, col2 = st.columns(2)

        with col1:
            # Descargar dataset completo
            csv_full = df.to_csv(index=False)
            st.download_button(
                label="📥 Descargar Dataset Completo (CSV)",
                data=csv_full,
                file_name="dataset_estudiantes_completo.csv",
                mime="text/csv"
            )

        with col2:
            # Descargar solo features usadas en clustering
            csv_features = df[feature_names + ['rendimiento']].to_csv(index=False)
            st.download_button(
                label="📥 Descargar Solo Variables de Análisis (CSV)",
                data=csv_features,
                file_name="dataset_variables_analisis.csv",
                mime="text/csv"
            )

else:
    # Sistema no inicializado
    st.warning("⚠️ Sistema no inicializado")
    st.info("""
    Para comenzar a usar el sistema:

    1. Ajusta los parámetros en el panel lateral (opcional)
    2. Haz clic en **🚀 Inicializar Sistema Completo**
    3. Espera a que el pipeline automático se complete

    El sistema ejecutará automáticamente:
    - ✅ Carga de datos
    - ✅ Clustering FCM
    - ✅ Generación de funciones de pertenencia
    - ✅ Extracción de reglas
    - ✅ Configuración del sistema Mamdani
    """)

# ===============================================================================
# FOOTER
# ===============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>Sistema Híbrido FCM + Mamdani | Predicción de Rendimiento Académico</p>
    <p>Pipeline 100% Automático | Sin Intervención Manual</p>
</div>
""", unsafe_allow_html=True)
