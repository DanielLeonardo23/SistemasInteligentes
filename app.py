"""
Sistema completo de lógica difusa con clusterización.
Interfaz interactiva usando Streamlit.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

from fuzzy_system import MamdaniFuzzySystem, FuzzyVariable, FuzzyRule
from membership_functions import TriangularMF, TrapezoidalMF, create_default_membership_functions
from fcm_clustering import FuzzyCMeans

# Configuración de la página
st.set_page_config(
    page_title="Sistema de Lógica Difusa - Rendimiento Académico",
    page_icon="📊",
    layout="wide"
)

# Título principal
st.title("🎓 Sistema de Lógica Difusa para Rendimiento Académico")
st.markdown("---")

# Cargar dataset
@st.cache_data
def load_data():
    """Carga el dataset."""
    try:
        df = pd.read_csv('bd_students_per_v2.csv')
        # Calcular rendimiento académico como promedio de las notas
        df['rendimiento'] = (df['english'] + df['math'] + df['science'] + 
                            df['social_science'] + df['art_culture']) / 5
        return df
    except Exception as e:
        st.error(f"Error al cargar el dataset: {e}")
        return None

df = load_data()

if df is None:
    st.stop()

# Inicializar sesión
if 'fuzzy_system' not in st.session_state:
    st.session_state.fuzzy_system = None
if 'fcm_model' not in st.session_state:
    st.session_state.fcm_model = None
if 'rules_from_clusters' not in st.session_state:
    st.session_state.rules_from_clusters = []

# Sidebar para configuración
with st.sidebar:
    st.header("⚙️ Configuración")
    
    # Selección de variables de entrada
    st.subheader("Variables de Entrada")
    use_studytime = st.checkbox("Horas de Estudio (studytime)", value=True)
    use_attendance = st.checkbox("Asistencia (attendance)", value=True)
    use_english = st.checkbox("Nota Inglés (english)", value=True)
    use_math = st.checkbox("Nota Matemáticas (math)", value=True)
    use_science = st.checkbox("Nota Ciencias (science)", value=True)
    use_social = st.checkbox("Nota Ciencias Sociales (social_science)", value=False)
    use_art = st.checkbox("Nota Arte/Cultura (art_culture)", value=False)
    use_age = st.checkbox("Edad (age)", value=False)
    use_family = st.checkbox("Tamaño Familia (family_size)", value=False)
    
    st.markdown("---")
    
    # Botón para reinicializar sistema
    if st.button("🔄 Reinicializar Sistema", type="secondary"):
        st.session_state.fuzzy_system = None
        st.session_state.input_vars = None
        st.session_state.output_var = None
        st.success("Sistema reinicializado. Recarga la página o navega a otra pestaña.")
    
    st.markdown("---")
    
    # Configuración de FCM
    st.subheader("Clusterización FCM")
    n_clusters = st.slider("Número de Clusters", 2, 8, 3)
    fcm_m = st.slider("Parámetro de Fuzzificación (m)", 1.5, 3.0, 2.0, 0.1)
    
    if st.button("🔍 Ejecutar FCM", type="primary"):
        with st.spinner("Ejecutando Fuzzy C-Means..."):
            # Seleccionar características
            features = []
            feature_names = []
            
            if use_studytime:
                features.append('studytime')
                feature_names.append('studytime')
            if use_attendance:
                features.append('attendance')
                feature_names.append('attendance')
            if use_english:
                features.append('english')
                feature_names.append('english')
            if use_math:
                features.append('math')
                feature_names.append('math')
            if use_science:
                features.append('science')
                feature_names.append('science')
            if use_social:
                features.append('social_science')
                feature_names.append('social_science')
            if use_art:
                features.append('art_culture')
                feature_names.append('art_culture')
            if use_age:
                features.append('age')
                feature_names.append('age')
            if use_family:
                features.append('family_size')
                feature_names.append('family_size')
            
            if len(features) < 2:
                st.error("Selecciona al menos 2 variables para clusterización.")
            else:
                # Preparar datos
                data = df[features].dropna()
                
                # Entrenar FCM
                fcm = FuzzyCMeans(n_clusters=n_clusters, m=fcm_m, max_iter=100)
                fcm.fit(data[features].values)
                
                st.session_state.fcm_model = fcm
                st.session_state.fcm_features = feature_names
                
                # Extraer reglas
                rules = fcm.extract_rules_from_clusters(feature_names, 'rendimiento')
                st.session_state.rules_from_clusters = rules
                
                st.success(f"FCM completado. {len(rules)} reglas generadas.")

# Tabs principales
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Sistema Difuso", 
    "📊 Funciones de Pertenencia", 
    "📝 Reglas Difusas",
    "🔬 Clusterización",
    "📈 Visualizaciones"
])

# TAB 1: Sistema Difuso Principal
with tab1:
    st.header("Sistema de Inferencia Difusa")
    
    # Inicializar sistema si no existe
    if st.session_state.fuzzy_system is None:
        # Crear variables de entrada
        input_vars = {}
        
        if use_studytime:
            studytime_var = FuzzyVariable('studytime', 0, 10)
            studytime_mfs = create_default_membership_functions('studytime', 0, 10, 3)
            for name, mf in studytime_mfs.items():
                studytime_var.add_membership_function(name, mf)
            input_vars['studytime'] = studytime_var
        
        if use_attendance:
            attendance_var = FuzzyVariable('attendance', 0, 100)
            attendance_mfs = create_default_membership_functions('attendance', 0, 100, 3)
            for name, mf in attendance_mfs.items():
                attendance_var.add_membership_function(name, mf)
            input_vars['attendance'] = attendance_var
        
        if use_english:
            english_var = FuzzyVariable('english', 0, 100)
            english_mfs = create_default_membership_functions('english', 0, 100, 3)
            for name, mf in english_mfs.items():
                english_var.add_membership_function(name, mf)
            input_vars['english'] = english_var
        
        if use_math:
            math_var = FuzzyVariable('math', 0, 100)
            math_mfs = create_default_membership_functions('math', 0, 100, 3)
            for name, mf in math_mfs.items():
                math_var.add_membership_function(name, mf)
            input_vars['math'] = math_var
        
        if use_science:
            science_var = FuzzyVariable('science', 0, 100)
            science_mfs = create_default_membership_functions('science', 0, 100, 3)
            for name, mf in science_mfs.items():
                science_var.add_membership_function(name, mf)
            input_vars['science'] = science_var
        
        # Variable de salida: Rendimiento Académico (usa trapezoidales para extremos)
        output_var = FuzzyVariable('rendimiento', 0, 100)
        output_mfs = create_default_membership_functions('rendimiento', 0, 100, 5, use_trapezoidal=True)
        for name, mf in output_mfs.items():
            output_var.add_membership_function(name, mf)
        
        # Crear sistema
        fuzzy_system = MamdaniFuzzySystem()
        for var in input_vars.values():
            fuzzy_system.add_input_variable(var)
        fuzzy_system.add_output_variable(output_var)
        
        # Reglas por defecto
        if use_studytime and use_attendance:
            fuzzy_system.add_rule(FuzzyRule(
                {'studytime': 'Alto', 'attendance': 'Alto'},
                ('rendimiento', 'Muy_Alto'),
                1.0
            ))
            fuzzy_system.add_rule(FuzzyRule(
                {'studytime': 'Medio', 'attendance': 'Medio'},
                ('rendimiento', 'Medio'),
                1.0
            ))
            fuzzy_system.add_rule(FuzzyRule(
                {'studytime': 'Bajo', 'attendance': 'Bajo'},
                ('rendimiento', 'Muy_Bajo'),
                1.0
            ))
        
        st.session_state.fuzzy_system = fuzzy_system
        st.session_state.input_vars = input_vars
        st.session_state.output_var = output_var
    
    # Sliders para variables de entrada
    st.subheader("Valores de Entrada")
    col1, col2, col3 = st.columns(3)
    
    crisp_inputs = {}
    
    with col1:
        if use_studytime:
            crisp_inputs['studytime'] = st.slider(
                "Horas de Estudio", 0.0, 10.0, 5.0, 0.1
            )
        if use_attendance:
            crisp_inputs['attendance'] = st.slider(
                "Asistencia (%)", 0.0, 100.0, 80.0, 1.0
            )
    
    with col2:
        if use_english:
            crisp_inputs['english'] = st.slider(
                "Nota Inglés", 0.0, 100.0, 75.0, 1.0
            )
        if use_math:
            crisp_inputs['math'] = st.slider(
                "Nota Matemáticas", 0.0, 100.0, 75.0, 1.0
            )
    
    with col3:
        if use_science:
            crisp_inputs['science'] = st.slider(
                "Nota Ciencias", 0.0, 100.0, 75.0, 1.0
            )
    
    # Realizar inferencia
    if st.button("🚀 Calcular Rendimiento", type="primary"):
        fuzzy_system = st.session_state.fuzzy_system
        
        # Inferencia
        result = fuzzy_system.infer(crisp_inputs, 'rendimiento')
        
        # Mostrar resultado mejorado
        st.subheader("🎯 Resultado de la Inferencia Difusa")
        
        rendimiento = result['crisp_output']
        
        # Determinar nivel y color
        if rendimiento >= 80:
            nivel = "Excelente 🟢"
            color = "green"
            color_hex = "#28a745"
        elif rendimiento >= 60:
            nivel = "Bueno 🟡"
            color = "lightgreen"
            color_hex = "#ffc107"
        elif rendimiento >= 40:
            nivel = "Regular 🟠"
            color = "orange"
            color_hex = "#fd7e14"
        else:
            nivel = "Bajo 🔴"
            color = "red"
            color_hex = "#dc3545"
        
        # Métricas principales
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Rendimiento Académico",
                f"{rendimiento:.2f}",
                nivel,
                delta_color="off"
            )
        
        with col2:
            # Comparar con promedio del dataset
            avg_rendimiento = df['rendimiento'].mean()
            diferencia = rendimiento - avg_rendimiento
            st.metric(
                "vs Promedio Dataset",
                f"{diferencia:+.2f}",
                f"Promedio: {avg_rendimiento:.2f}"
            )
        
        with col3:
            # Percentil
            percentil = (df['rendimiento'] <= rendimiento).sum() / len(df) * 100
            st.metric(
                "Percentil",
                f"{percentil:.1f}%",
                "de estudiantes"
            )
        
        with col4:
            # Calificación en letras
            if rendimiento >= 90:
                letra = "A+"
            elif rendimiento >= 80:
                letra = "A"
            elif rendimiento >= 70:
                letra = "B"
            elif rendimiento >= 60:
                letra = "C"
            else:
                letra = "D"
            st.metric("Calificación", letra)
        
        # Gráficos mejorados
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Gráfico de la salida difusa mejorado
            fig = go.Figure()
            
            # Área de la salida difusa
            fig.add_trace(go.Scatter(
                x=result['x_range'],
                y=result['fuzzy_output'],
                fill='tozeroy',
                name='Salida Difusa',
                line=dict(color=color_hex, width=3),
                fillcolor=f"rgba({int(color_hex[1:3], 16)}, {int(color_hex[3:5], 16)}, {int(color_hex[5:7], 16)}, 0.3)"
            ))
            
            # Línea vertical del valor crisp
            fig.add_vline(
                x=rendimiento,
                line_dash="dash",
                line_color="red",
                line_width=3,
                annotation_text=f"Rendimiento: {rendimiento:.2f}",
                annotation_position="top"
            )
            
            # Zonas de rendimiento
            fig.add_vrect(
                x0=0, x1=40,
                fillcolor="red", opacity=0.1,
                layer="below", line_width=0,
                annotation_text="Bajo", annotation_position="top left"
            )
            fig.add_vrect(
                x0=40, x1=60,
                fillcolor="orange", opacity=0.1,
                layer="below", line_width=0,
                annotation_text="Regular", annotation_position="top"
            )
            fig.add_vrect(
                x0=60, x1=80,
                fillcolor="yellow", opacity=0.1,
                layer="below", line_width=0,
                annotation_text="Bueno", annotation_position="top"
            )
            fig.add_vrect(
                x0=80, x1=100,
                fillcolor="green", opacity=0.1,
                layer="below", line_width=0,
                annotation_text="Excelente", annotation_position="top right"
            )
            
            fig.update_layout(
                title="Salida Difusa y Valor Desfuzzificado",
                xaxis_title="Rendimiento Académico (0-100)",
                yaxis_title="Grado de Pertenencia (0-1)",
                height=450,
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True, key="fuzzy_output_chart")
        
        with col2:
            # Indicador circular de rendimiento
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = rendimiento,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Rendimiento"},
                delta = {'reference': 50},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': color_hex},
                    'steps': [
                        {'range': [0, 40], 'color': "lightgray"},
                        {'range': [40, 60], 'color': "gray"},
                        {'range': [60, 80], 'color': "lightyellow"},
                        {'range': [80, 100], 'color': "lightgreen"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, use_container_width=True, key="gauge_rendimiento")
            
            # Barra de progreso mejorada
            st.markdown(f"**Progreso:** {rendimiento:.1f}%")
            st.progress(rendimiento / 100)
        
        # Valores fuzzificados mejorados
        st.markdown("### 🔍 Análisis de Entradas Fuzzificadas")
        
        cols_fuzz = st.columns(min(len(crisp_inputs), 3))
        
        for idx, (var_name, value) in enumerate(crisp_inputs.items()):
            if var_name in st.session_state.input_vars:
                with cols_fuzz[idx % len(cols_fuzz)]:
                    fuzzified = st.session_state.input_vars[var_name].fuzzify(value)
                    
                    st.markdown(f"**{var_name.replace('_', ' ').title()}**")
                    st.write(f"Valor: `{value:.2f}`")
                    
                    # Gráfico de barras para grados de pertenencia
                    sets_activos = {k: v for k, v in fuzzified.items() if v > 0.01}
                    
                    if sets_activos:
                        fig_bar = go.Figure(data=[
                            go.Bar(
                                x=list(sets_activos.keys()),
                                y=list(sets_activos.values()),
                                marker_color='lightblue',
                                text=[f"{v:.3f}" for v in sets_activos.values()],
                                textposition='auto'
                            )
                        ])
                        fig_bar.update_layout(
                            title=f"Grados de Pertenencia",
                            yaxis_title="Grado",
                            yaxis_range=[0, 1],
                            height=250,
                            showlegend=False
                        )
                        st.plotly_chart(fig_bar, use_container_width=True, key=f"fuzzified_bar_{var_name}")

# TAB 2: Funciones de Pertenencia
with tab2:
    st.header("Edición de Funciones de Pertenencia")
    
    if st.session_state.fuzzy_system is None:
        st.info("Inicializa el sistema en la pestaña 'Sistema Difuso' primero.")
    else:
        # Seleccionar variable
        var_options = list(st.session_state.input_vars.keys()) + ['rendimiento']
        selected_var = st.selectbox("Seleccionar Variable", var_options)
        
        if selected_var == 'rendimiento':
            var = st.session_state.output_var
        else:
            var = st.session_state.input_vars[selected_var]
        
        st.subheader(f"Funciones de Pertenencia: {selected_var}")
        
        # Mostrar funciones actuales
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig, ax = plt.subplots(figsize=(10, 6))
            x_range = (var.min_val, var.max_val)
            x = np.linspace(x_range[0], x_range[1], 1000)
            
            for mf_name, mf in var.membership_functions.items():
                y = mf.evaluate(x)
                ax.plot(x, y, label=mf_name, linewidth=2)
            
            ax.set_xlabel('Valor')
            ax.set_ylabel('Grado de Pertenencia')
            ax.set_title(f'Funciones de Pertenencia: {selected_var}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 1.1])
            st.pyplot(fig)
        
        with col2:
            st.subheader("Editar Función")
            mf_names = list(var.membership_functions.keys())
            selected_mf = st.selectbox("Función a Editar", mf_names)
            
            if selected_mf:
                mf = var.membership_functions[selected_mf]
                st.write(f"Tipo: {type(mf).__name__}")
                st.write(f"Parámetros: {mf.params}")
                
                # Editor de parámetros
                if isinstance(mf, TriangularMF):
                    st.write("**Parámetros Triangulares:**")
                    a = st.number_input("a (izquierdo)", value=float(mf.a), 
                                       min_value=float(var.min_val), 
                                       max_value=float(var.max_val))
                    b = st.number_input("b (centro)", value=float(mf.b), 
                                       min_value=float(var.min_val), 
                                       max_value=float(var.max_val))
                    c = st.number_input("c (derecho)", value=float(mf.c), 
                                       min_value=float(var.min_val), 
                                       max_value=float(var.max_val))
                    
                    if st.button("Actualizar"):
                        new_mf = TriangularMF(selected_mf, a, b, c)
                        var.membership_functions[selected_mf] = new_mf
                        st.success("Función actualizada!")
                        st.rerun()
                
                elif isinstance(mf, TrapezoidalMF):
                    st.write("**Parámetros Trapezoidales:**")
                    a = st.number_input("a (izquierdo)", value=float(mf.a),
                                       min_value=float(var.min_val),
                                       max_value=float(var.max_val))
                    b = st.number_input("b (inicio meseta)", value=float(mf.b),
                                       min_value=float(var.min_val),
                                       max_value=float(var.max_val))
                    c = st.number_input("c (fin meseta)", value=float(mf.c),
                                       min_value=float(var.min_val),
                                       max_value=float(var.max_val))
                    d = st.number_input("d (derecho)", value=float(mf.d),
                                       min_value=float(var.min_val),
                                       max_value=float(var.max_val))
                    
                    if st.button("Actualizar"):
                        new_mf = TrapezoidalMF(selected_mf, a, b, c, d)
                        var.membership_functions[selected_mf] = new_mf
                        st.success("Función actualizada!")
                        st.rerun()

# TAB 3: Reglas Difusas
with tab3:
    st.header("Gestión de Reglas Difusas")
    
    if st.session_state.fuzzy_system is None:
        st.info("Inicializa el sistema en la pestaña 'Sistema Difuso' primero.")
    else:
        fuzzy_system = st.session_state.fuzzy_system
        
        # Mostrar reglas actuales
        st.subheader("Reglas Actuales")
        rules = fuzzy_system.get_rules_summary()
        
        if rules:
            for i, rule_str in enumerate(rules):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.write(f"**Regla {i+1}:** {rule_str}")
                with col2:
                    if st.button("Eliminar", key=f"del_{i}"):
                        fuzzy_system.remove_rule(i)
                        st.rerun()
        else:
            st.info("No hay reglas definidas.")
        
        st.markdown("---")
        
        # Añadir nueva regla
        st.subheader("Añadir Nueva Regla")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Antecedentes (IF):**")
            antecedents = {}
            
            for var_name in st.session_state.input_vars.keys():
                var = st.session_state.input_vars[var_name]
                sets = list(var.membership_functions.keys())
                selected_set = st.selectbox(
                    f"{var_name}",
                    sets,
                    key=f"antecedent_{var_name}"
                )
                if selected_set:
                    antecedents[var_name] = selected_set
        
        with col2:
            st.write("**Consecuente (THEN):**")
            output_var = st.session_state.output_var
            output_sets = list(output_var.membership_functions.keys())
            consequent_set = st.selectbox(
                "rendimiento",
                output_sets,
                key="consequent"
            )
            
            weight = st.slider("Peso de la Regla", 0.0, 1.0, 1.0, 0.1)
        
        if st.button("➕ Añadir Regla"):
            if antecedents and consequent_set:
                new_rule = FuzzyRule(
                    antecedents,
                    ('rendimiento', consequent_set),
                    weight
                )
                fuzzy_system.add_rule(new_rule)
                st.success("Regla añadida!")
                st.rerun()
            else:
                st.error("Completa todos los campos.")
        
        # Importar reglas desde clusters
        if st.session_state.rules_from_clusters:
            st.markdown("---")
            st.subheader("Reglas desde Clusterización")
            
            if st.button("📥 Importar Reglas desde FCM"):
                for rule_dict in st.session_state.rules_from_clusters:
                    rule = FuzzyRule(
                        rule_dict['antecedents'],
                        rule_dict['consequent'],
                        rule_dict['weight']
                    )
                    fuzzy_system.add_rule(rule)
                st.success(f"{len(st.session_state.rules_from_clusters)} reglas importadas!")
                st.rerun()

# TAB 4: Clusterización
with tab4:
    st.header("Análisis de Clusterización FCM")
    
    # Explicación de qué son los clusters
    with st.expander("📖 ¿Qué son los Clusters y qué información me dan?", expanded=False):
        st.markdown("""
        ### ¿Qué es un Cluster?
        Un **cluster** es un grupo de estudiantes que tienen características similares entre sí.
        El algoritmo Fuzzy C-Means agrupa automáticamente a los estudiantes en clusters basándose
        en las variables que seleccionaste (horas de estudio, asistencia, notas, etc.).
        
        ### ¿Qué información me da?
        
        **1. Centroides (Valores Promedio):**
        - Cada cluster tiene un **centroide**, que es como el "estudiante promedio" de ese grupo
        - Los valores del centroide te muestran las características típicas de ese cluster
        - **Ejemplo:** Si el Cluster 1 tiene centroide con attendance=6.6 y english=84.5, significa
          que los estudiantes de ese cluster tienen en promedio 6.6 horas de asistencia y 84.5 en inglés
        
        **2. Perfiles de Estudiantes:**
        - **Cluster 1 (Alto Rendimiento):** Estudiantes con buenas notas, alta asistencia, muchas horas de estudio
        - **Cluster 2 (Bajo Rendimiento):** Estudiantes con notas bajas, poca asistencia, pocas horas de estudio
        - **Cluster 3 (Rendimiento Medio):** Estudiantes con características intermedias
        
        **3. Distribución:**
        - Te muestra cuántos estudiantes hay en cada grupo
        - Si todos los clusters tienen tamaños similares, significa que los estudiantes están bien distribuidos
        
        **4. Reglas Automáticas:**
        - Los clusters pueden generar reglas difusas automáticamente
        - Estas reglas capturan patrones como: "Si un estudiante tiene características del Cluster 1, 
          entonces su rendimiento será Alto"
        
        ### ¿Cómo usar esta información?
        - **Identificar patrones:** Ver qué características están asociadas con buen/mal rendimiento
        - **Clasificar nuevos estudiantes:** Ver a qué cluster pertenecería un estudiante nuevo
        - **Generar reglas:** Usar los clusters para crear reglas difusas automáticamente
        """)
    
    if st.session_state.fcm_model is None:
        st.info("Ejecuta FCM desde el sidebar para ver los resultados aquí.")
    else:
        fcm = st.session_state.fcm_model
        feature_names = st.session_state.fcm_features
        
        # Estadísticas de clusters
        st.subheader("Estadísticas de Clusters")
        cluster_labels = fcm.get_cluster_labels()
        centroids = fcm.get_cluster_centroids()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Número de Clusters", fcm.n_clusters)
        with col2:
            st.metric("Parámetro m", fcm.m)
        with col3:
            st.metric("Datos Clusterizados", len(cluster_labels))
        
        # Tabla de centroides con interpretación y visualización mejorada
        st.subheader("📊 Centroides de Clusters - Comparación Visual")
        
        centroids_df = pd.DataFrame(
            centroids,
            columns=feature_names,
            index=[f"Cluster {i+1}" for i in range(fcm.n_clusters)]
        )
        
        # Crear visualización comparativa con heatmap
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Heatmap de centroides normalizados para mejor comparación
            centroids_normalized = centroids_df.copy()
            for col in feature_names:
                if col in ['studytime', 'attendance', 'english', 'math', 'science', 'social_science', 'art_culture']:
                    max_val = centroids_df[col].max()
                    min_val = centroids_df[col].min()
                    if max_val != min_val:
                        centroids_normalized[col] = (centroids_df[col] - min_val) / (max_val - min_val) * 100
                    else:
                        centroids_normalized[col] = 50
            
            fig_heatmap = px.imshow(
                centroids_normalized.T,
                labels=dict(x="Cluster", y="Variable", color="Valor Normalizado (%)"),
                x=[f"Cluster {i+1}" for i in range(fcm.n_clusters)],
                y=feature_names,
                color_continuous_scale="RdYlGn",
                aspect="auto",
                title="Mapa de Calor - Comparación de Clusters (Normalizado 0-100%)"
            )
            fig_heatmap.update_layout(height=400)
            st.plotly_chart(fig_heatmap, use_container_width=True, key="centroids_heatmap")
        
        with col2:
            st.markdown("### 💡 Interpretación")
            st.info("""
            **Mapa de Calor:**
            - 🟢 Verde = Valores altos
            - 🟡 Amarillo = Valores medios  
            - 🔴 Rojo = Valores bajos
            
            Compara visualmente qué variables son más altas/bajas en cada cluster.
            """)
        
        # Tabla con formato mejorado
        st.markdown("### 📋 Valores Numéricos Detallados")
        
        # Aplicar formato condicional a la tabla
        def color_cells(df_subset):
            """Colorea las celdas según el valor."""
            # Crear DataFrame del mismo tamaño con estilos
            styles = pd.DataFrame('', index=df_subset.index, columns=df_subset.columns)
            
            for col in df_subset.columns:
                for idx in df_subset.index:
                    val = df_subset.loc[idx, col]
                    if pd.isna(val):
                        continue
                    
                    # Determinar rango según la variable
                    if col in ['studytime', 'attendance']:
                        if val >= 7:
                            styles.loc[idx, col] = 'background-color: #90EE90'  # Verde claro
                        elif val >= 4:
                            styles.loc[idx, col] = 'background-color: #FFE4B5'  # Amarillo claro
                        else:
                            styles.loc[idx, col] = 'background-color: #FFB6C1'  # Rojo claro
                    elif col in ['english', 'math', 'science', 'social_science', 'art_culture']:
                        if val >= 80:
                            styles.loc[idx, col] = 'background-color: #90EE90'
                        elif val >= 60:
                            styles.loc[idx, col] = 'background-color: #FFE4B5'
                        else:
                            styles.loc[idx, col] = 'background-color: #FFB6C1'
            
            return styles
        
        styled_df = centroids_df.style.apply(color_cells, subset=feature_names, axis=None)
        st.dataframe(styled_df, use_container_width=True, height=200)
        
        # Gráfico de barras comparativo
        st.markdown("### 📊 Comparación Visual por Variable")
        
        # Seleccionar variable para comparar
        var_comparar = st.selectbox(
            "Selecciona una variable para comparar entre clusters:",
            feature_names,
            key="var_comparar_cluster"
        )
        
        fig_comparativo = go.Figure()
        
        colors_cluster = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#BC4749']
        
        for i in range(fcm.n_clusters):
            fig_comparativo.add_trace(go.Bar(
                x=[f"Cluster {i+1}"],
                y=[centroids_df.loc[f"Cluster {i+1}", var_comparar]],
                name=f"Cluster {i+1}",
                marker_color=colors_cluster[i % len(colors_cluster)],
                text=[f"{centroids_df.loc[f'Cluster {i+1}', var_comparar]:.2f}"],
                textposition='auto',
            ))
        
        fig_comparativo.update_layout(
            title=f"Comparación de {var_comparar} entre Clusters",
            xaxis_title="Cluster",
            yaxis_title=var_comparar,
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig_comparativo, use_container_width=True, key=f"cluster_comparison_{var_comparar}")
        
        # Análisis interpretativo
        st.subheader("📊 Análisis Interpretativo")
        
        # Determinar perfil de cada cluster
        col1, col2, col3 = st.columns(3)
        
        # Calcular promedio de notas si están disponibles
        nota_cols = [col for col in feature_names if col in ['english', 'math', 'science', 'social_science', 'art_culture']]
        
        with col1:
            if len(nota_cols) > 0:
                avg_notas = centroids_df[nota_cols].mean(axis=1)
                cluster_1_avg = avg_notas.iloc[0]
                if cluster_1_avg >= 80:
                    perfil = "🟢 Alto Rendimiento"
                elif cluster_1_avg >= 60:
                    perfil = "🟡 Rendimiento Medio"
                else:
                    perfil = "🔴 Bajo Rendimiento"
                st.metric("Cluster 1", f"{cluster_1_avg:.1f}", perfil)
        
        with col2:
            if len(nota_cols) > 0 and len(avg_notas) > 1:
                cluster_2_avg = avg_notas.iloc[1]
                if cluster_2_avg >= 80:
                    perfil = "🟢 Alto Rendimiento"
                elif cluster_2_avg >= 60:
                    perfil = "🟡 Rendimiento Medio"
                else:
                    perfil = "🔴 Bajo Rendimiento"
                st.metric("Cluster 2", f"{cluster_2_avg:.1f}", perfil)
        
        with col3:
            if len(nota_cols) > 0 and len(avg_notas) > 2:
                cluster_3_avg = avg_notas.iloc[2]
                if cluster_3_avg >= 80:
                    perfil = "🟢 Alto Rendimiento"
                elif cluster_3_avg >= 60:
                    perfil = "🟡 Rendimiento Medio"
                else:
                    perfil = "🔴 Bajo Rendimiento"
                st.metric("Cluster 3", f"{cluster_3_avg:.1f}", perfil)
        
        # Descripción detallada de cada cluster
        st.markdown("### 🔍 Descripción Detallada de Clusters")
        
        for i in range(fcm.n_clusters):
            with st.expander(f"Cluster {i+1} - Detalles", expanded=(i == 0)):
                cluster_data = centroids_df.iloc[i]
                st.write("**Características promedio de este cluster:**")
                
                # Mostrar valores destacados
                for var_name in feature_names:
                    value = cluster_data[var_name]
                    
                    # Determinar si es alto, medio o bajo según el rango de la variable
                    if var_name == 'studytime':
                        if value >= 7:
                            nivel = "🟢 Alto"
                        elif value >= 4:
                            nivel = "🟡 Medio"
                        else:
                            nivel = "🔴 Bajo"
                    elif var_name == 'attendance':
                        if value >= 80:
                            nivel = "🟢 Alto"
                        elif value >= 60:
                            nivel = "🟡 Medio"
                        else:
                            nivel = "🔴 Bajo"
                    elif var_name in ['english', 'math', 'science', 'social_science', 'art_culture']:
                        if value >= 80:
                            nivel = "🟢 Alto"
                        elif value >= 60:
                            nivel = "🟡 Medio"
                        else:
                            nivel = "🔴 Bajo"
                    else:
                        nivel = ""
                    
                    st.write(f"- **{var_name}:** {value:.2f} {nivel}")
                
                # Contar estudiantes en este cluster
                n_estudiantes = np.sum(cluster_labels == i)
                porcentaje = (n_estudiantes / len(cluster_labels)) * 100
                st.write(f"\n**Estudiantes en este cluster:** {n_estudiantes} ({porcentaje:.1f}% del total)")
        
        # Distribución de clusters mejorada
        st.subheader("📈 Distribución de Estudiantes por Cluster")
        
        cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
        cluster_percentages = (cluster_counts / len(cluster_labels) * 100).round(1)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Gráfico de barras mejorado
            fig_dist = go.Figure()
            
            colors_dist = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#BC4749']
            
            for i, cluster_idx in enumerate(cluster_counts.index):
                count = cluster_counts.iloc[i]
                pct = cluster_percentages.iloc[i]
                
                fig_dist.add_trace(go.Bar(
                    x=[f"Cluster {cluster_idx+1}"],
                    y=[count],
                    name=f"Cluster {cluster_idx+1}",
                    marker_color=colors_dist[cluster_idx % len(colors_dist)],
                    text=[f"{count:,}<br>({pct}%)"],
                    textposition='auto',
                    hovertemplate=f"Cluster {cluster_idx+1}<br>Estudiantes: {count:,}<br>Porcentaje: {pct}%<extra></extra>"
                ))
            
            fig_dist.update_layout(
                title="Distribución de Estudiantes por Cluster",
                xaxis_title="Cluster",
                yaxis_title="Número de Estudiantes",
                height=400,
                showlegend=False
            )
            st.plotly_chart(fig_dist, use_container_width=True, key="cluster_distribution_bar")
        
        with col2:
            st.markdown("### 📊 Resumen")
            for i, cluster_idx in enumerate(cluster_counts.index):
                count = cluster_counts.iloc[i]
                pct = cluster_percentages.iloc[i]
                st.metric(
                    f"Cluster {cluster_idx+1}",
                    f"{count:,}",
                    f"{pct}% del total"
                )
            
            # Gráfico de pastel
            fig_pie = px.pie(
                values=cluster_counts.values,
                names=[f"Cluster {i+1}" for i in cluster_counts.index],
                title="Distribución Porcentual",
                color_discrete_sequence=colors_dist[:len(cluster_counts)]
            )
            fig_pie.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig_pie, use_container_width=True, key="cluster_distribution_pie")
        
        # Visualización 2D (si hay al menos 2 features)
        if len(feature_names) >= 2:
            st.subheader("Visualización 2D")
            feat1 = st.selectbox("Feature 1", feature_names, index=0, key="feat1")
            feat2 = st.selectbox("Feature 2", feature_names, index=min(1, len(feature_names)-1), key="feat2")
            
            feat1_idx = feature_names.index(feat1)
            feat2_idx = feature_names.index(feat2)
            
            # Crear gráfico
            fig = go.Figure()
            
            colors = px.colors.qualitative.Set3
            for i in range(fcm.n_clusters):
                mask = cluster_labels == i
                fig.add_trace(go.Scatter(
                    x=fcm.data[mask, feat1_idx],
                    y=fcm.data[mask, feat2_idx],
                    mode='markers',
                    name=f'Cluster {i+1}',
                    marker=dict(color=colors[i % len(colors)], size=5, opacity=0.6)
                ))
            
            # Centroides
            fig.add_trace(go.Scatter(
                x=centroids[:, feat1_idx],
                y=centroids[:, feat2_idx],
                mode='markers',
                name='Centroides',
                marker=dict(
                    color='red',
                    size=15,
                    symbol='x',
                    line=dict(width=2, color='black')
                )
            ))
            
            fig.update_layout(
                title="Fuzzy C-Means Clustering",
                xaxis_title=feat1,
                yaxis_title=feat2,
                height=600
            )
            st.plotly_chart(fig, use_container_width=True, key=f"fcm_2d_{feat1}_{feat2}")

# TAB 5: Visualizaciones
with tab5:
    st.header("📈 Visualizaciones y Análisis del Dataset")
    
    # Resumen rápido
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Estudiantes", f"{len(df):,}")
    with col2:
        st.metric("Rendimiento Promedio", f"{df['rendimiento'].mean():.2f}")
    with col3:
        st.metric("Rendimiento Máximo", f"{df['rendimiento'].max():.2f}")
    with col4:
        st.metric("Rendimiento Mínimo", f"{df['rendimiento'].min():.2f}")
    
    st.markdown("---")
    
    # Estadísticas descriptivas mejoradas
    st.subheader("📊 Estadísticas Descriptivas")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col != 'id']  # Excluir ID
    
    # Tabla con formato mejorado
    stats_df = df[numeric_cols].describe().T
    stats_df = stats_df.round(2)
    st.dataframe(stats_df, use_container_width=True, height=300)
    
    st.markdown("---")
    
    # Distribución de rendimiento mejorada
    st.subheader("📉 Distribución del Rendimiento Académico")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Histograma mejorado
        fig_hist = go.Figure()
        
        fig_hist.add_trace(go.Histogram(
            x=df['rendimiento'],
            nbinsx=50,
            marker_color='#2E86AB',
            marker_line_color='#1a5f7a',
            marker_line_width=1,
            opacity=0.7,
            name='Frecuencia'
        ))
        
        # Agregar líneas de referencia
        mean_rend = df['rendimiento'].mean()
        median_rend = df['rendimiento'].median()
        
        fig_hist.add_vline(
            x=mean_rend,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Media: {mean_rend:.2f}",
            annotation_position="top"
        )
        
        fig_hist.add_vline(
            x=median_rend,
            line_dash="dot",
            line_color="green",
            annotation_text=f"Mediana: {median_rend:.2f}",
            annotation_position="top"
        )
        
        fig_hist.update_layout(
            title="Distribución del Rendimiento Académico",
            xaxis_title="Rendimiento",
            yaxis_title="Frecuencia",
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig_hist, use_container_width=True, key="rendimiento_histogram")
    
    with col2:
        st.markdown("### 📊 Resumen")
        st.metric("Media", f"{mean_rend:.2f}")
        st.metric("Mediana", f"{median_rend:.2f}")
        st.metric("Desviación Estándar", f"{df['rendimiento'].std():.2f}")
        
        # Box plot
        fig_box = px.box(
            df,
            y='rendimiento',
            title="Box Plot - Rendimiento",
            labels={'rendimiento': 'Rendimiento'}
        )
        fig_box.update_layout(height=300)
        st.plotly_chart(fig_box, use_container_width=True, key="rendimiento_boxplot")
    
    st.markdown("---")
    
    # Correlaciones mejoradas
    st.subheader("🔗 Matriz de Correlación")
    st.markdown("**💡 Interpretación:** Valores cercanos a 1 (rojo) indican correlación positiva fuerte. Valores cercanos a -1 (azul) indican correlación negativa fuerte.")
    
    corr_cols = ['studytime', 'attendance', 'english', 'math', 'science', 'rendimiento']
    corr_cols = [col for col in corr_cols if col in df.columns]
    corr_data = df[corr_cols].corr()
    
    fig_corr = px.imshow(
        corr_data,
        labels=dict(color="Correlación"),
        x=corr_cols,
        y=corr_cols,
        color_continuous_scale="RdBu",
        aspect="auto",
        text_auto=True,
        title="Matriz de Correlación entre Variables"
    )
    fig_corr.update_layout(height=500)
    st.plotly_chart(fig_corr, use_container_width=True, key="correlation_matrix")
    
    st.markdown("---")
    
    # Scatter plots mejorados
    st.subheader("🔍 Relaciones entre Variables")
    
    col1, col2 = st.columns(2)
    
    with col1:
        x_var = st.selectbox("Variable X", corr_cols, key="scatter_x")
    with col2:
        y_var = st.selectbox("Variable Y", corr_cols, key="scatter_y", index=1)
    
    if x_var != y_var:
        # Calcular correlación
        correlacion = df[x_var].corr(df[y_var])
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            fig_scatter = px.scatter(
                df,
                x=x_var,
                y=y_var,
                color='rendimiento',
                color_continuous_scale="Viridis",
                title=f"{x_var} vs {y_var} (Correlación: {correlacion:.3f})",
                labels={x_var: x_var, y_var: y_var, 'rendimiento': 'Rendimiento'},
                hover_data=['rendimiento'],
                size_max=10
            )
            fig_scatter.update_layout(height=500)
            st.plotly_chart(fig_scatter, use_container_width=True, key=f"scatter_{x_var}_{y_var}")
        
        with col2:
            st.markdown("### 📊 Métricas")
            st.metric("Correlación", f"{correlacion:.3f}")
            
            if abs(correlacion) > 0.7:
                fuerza = "Fuerte"
            elif abs(correlacion) > 0.4:
                fuerza = "Moderada"
            else:
                fuerza = "Débil"
            
            st.info(f"**Fuerza:** {fuerza}")
            
            if correlacion > 0:
                st.success("Correlación positiva: cuando una aumenta, la otra también")
            else:
                st.warning("Correlación negativa: cuando una aumenta, la otra disminuye")

