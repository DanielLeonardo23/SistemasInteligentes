"""
===============================================================================
MÓDULO: CLUSTER VALIDATION
===============================================================================
Propósito: Determinar el número óptimo de clusters para un dataset usando
           múltiples métricas de validación.

Métricas implementadas:
    1. Elbow Method (Inercia/WCSS)
    2. Silhouette Score (Coeficiente de Silueta)
    3. Davies-Bouldin Index (Índice Davies-Bouldin)

Uso:
    validator = ClusterValidator()
    optimal_k = validator.find_optimal_clusters(data, k_range=(2, 10))
    validator.plot_validation_metrics()

===============================================================================
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
from sklearn.metrics import silhouette_score, davies_bouldin_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class ClusterValidator:
    """
    Validador de clusters para determinar el número óptimo.
    
    Implementa 3 métricas de validación interna:
    - Elbow Method: Busca el "codo" en la curva de inercia
    - Silhouette Score: Mide qué tan bien separados están los clusters (0-1, mayor es mejor)
    - Davies-Bouldin Index: Mide la similitud entre clusters (menor es mejor)
    """
    
    def __init__(self):
        self.results = {}
        self.data = None
        self.k_range = None
        
    def find_optimal_clusters(self, data: np.ndarray, 
                             k_range: Tuple[int, int] = (2, 10),
                             m: float = 2.0) -> Dict:
        """
        Encuentra el número óptimo de clusters probando diferentes valores de k.
        
        Args:
            data: Datos normalizados (n_samples, n_features)
            k_range: Rango de clusters a probar (min, max)
            m: Parámetro de fuzziness para FCM
            
        Returns:
            Diccionario con resultados y recomendación
        """
        from fcm import FuzzyCMeansClusterer
        
        print(f"\n{'='*70}")
        print(f"VALIDACIÓN DE CLUSTERS")
        print(f"{'='*70}")
        print(f"Probando k = {k_range[0]} hasta k = {k_range[1]}")
        print(f"Dataset: {data.shape[0]} muestras, {data.shape[1]} features")
        
        self.data = data
        self.k_range = range(k_range[0], k_range[1] + 1)
        
        inertias = []
        silhouette_scores = []
        davies_bouldin_scores = []
        
        for k in self.k_range:
            print(f"\n→ Probando k = {k}...")
            
            # Ejecutar FCM
            fcm = FuzzyCMeansClusterer(n_clusters=k, m=m, max_iter=150, 
                                      error=1e-6, random_state=42)
            fcm.fit(data, feature_names=[f"feat_{i}" for i in range(data.shape[1])])
            
            # Obtener etiquetas crisp (cluster con mayor pertenencia)
            labels = fcm.get_cluster_labels()
            
            # MÉTRICA 1: Inercia (WCSS - Within-Cluster Sum of Squares)
            # Suma de distancias al cuadrado de cada punto a su centroide
            centroids = fcm.get_centroids()
            inertia = 0
            for i in range(len(data)):
                cluster_id = labels[i]
                distance = np.linalg.norm(data[i] - centroids[cluster_id])
                inertia += distance ** 2
            inertias.append(inertia)
            
            # MÉTRICA 2: Silhouette Score
            # Mide qué tan similar es un punto a su propio cluster vs otros clusters
            # Rango: [-1, 1], donde 1 = perfectamente separado
            if k > 1:
                silhouette = silhouette_score(data, labels)
                silhouette_scores.append(silhouette)
            else:
                silhouette_scores.append(0)
            
            # MÉTRICA 3: Davies-Bouldin Index
            # Mide la similitud promedio entre cada cluster y su más similar
            # Menor es mejor (0 = clusters perfectamente separados)
            if k > 1:
                db_score = davies_bouldin_score(data, labels)
                davies_bouldin_scores.append(db_score)
            else:
                davies_bouldin_scores.append(float('inf'))
            
            print(f"   Inercia: {inertia:.2f}")
            print(f"   Silhouette: {silhouette_scores[-1]:.3f}")
            print(f"   Davies-Bouldin: {davies_bouldin_scores[-1]:.3f}")
        
        # Guardar resultados
        self.results = {
            'k_values': list(self.k_range),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'davies_bouldin_scores': davies_bouldin_scores
        }
        
        # Determinar k óptimo
        optimal_k = self._determine_optimal_k()
        
        print(f"\n{'='*70}")
        print(f"RECOMENDACIÓN: k = {optimal_k}")
        print(f"{'='*70}\n")
        
        return {
            'optimal_k': optimal_k,
            'results': self.results
        }
    
    def _determine_optimal_k(self) -> int:
        """
        Determina el k óptimo basándose en las 3 métricas.
        
        Estrategia:
        1. Elbow Method: Buscar el mayor cambio en la segunda derivada
        2. Silhouette: Buscar el máximo
        3. Davies-Bouldin: Buscar el mínimo
        4. Combinar las 3 recomendaciones
        """
        k_values = self.results['k_values']
        
        # MÉTODO 1: Elbow (segunda derivada de inercia)
        inertias = np.array(self.results['inertias'])
        if len(inertias) >= 3:
            # Calcular segunda derivada
            first_derivative = np.diff(inertias)
            second_derivative = np.diff(first_derivative)
            # El codo está donde la segunda derivada es máxima (mayor cambio)
            elbow_idx = np.argmax(second_derivative) + 2  # +2 por los dos diff
            k_elbow = k_values[min(elbow_idx, len(k_values) - 1)]
        else:
            k_elbow = k_values[0]
        
        # MÉTODO 2: Silhouette máximo
        silhouette_scores = self.results['silhouette_scores']
        k_silhouette = k_values[np.argmax(silhouette_scores)]
        
        # MÉTODO 3: Davies-Bouldin mínimo
        db_scores = self.results['davies_bouldin_scores']
        k_davies_bouldin = k_values[np.argmin(db_scores)]
        
        print(f"\nRecomendaciones por método:")
        print(f"  • Elbow Method: k = {k_elbow}")
        print(f"  • Silhouette Score: k = {k_silhouette}")
        print(f"  • Davies-Bouldin: k = {k_davies_bouldin}")
        
        # Votación: usar el k más común
        votes = [k_elbow, k_silhouette, k_davies_bouldin]
        optimal_k = max(set(votes), key=votes.count)
        
        # Si hay empate, priorizar Silhouette (más confiable)
        if votes.count(optimal_k) == 1:
            optimal_k = k_silhouette
        
        return optimal_k
    
    def plot_validation_metrics(self) -> go.Figure:
        """
        Crea gráfico interactivo con las 3 métricas de validación.
        
        Returns:
            Figura de Plotly con 3 subplots
        """
        if not self.results:
            raise ValueError("Primero ejecuta find_optimal_clusters()")
        
        k_values = self.results['k_values']
        
        # Crear subplots
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=(
                '📉 Elbow Method (Inercia/WCSS)',
                '📊 Silhouette Score (Mayor es Mejor)',
                '📈 Davies-Bouldin Index (Menor es Mejor)'
            ),
            vertical_spacing=0.12
        )
        
        # SUBPLOT 1: Elbow Method
        fig.add_trace(
            go.Scatter(
                x=k_values,
                y=self.results['inertias'],
                mode='lines+markers',
                name='Inercia',
                line=dict(color='#636EFA', width=3),
                marker=dict(size=10)
            ),
            row=1, col=1
        )
        
        # SUBPLOT 2: Silhouette Score
        fig.add_trace(
            go.Scatter(
                x=k_values,
                y=self.results['silhouette_scores'],
                mode='lines+markers',
                name='Silhouette',
                line=dict(color='#00CC96', width=3),
                marker=dict(size=10),
                fill='tozeroy',
                fillcolor='rgba(0, 204, 150, 0.2)'
            ),
            row=2, col=1
        )
        
        # Marcar el máximo
        max_idx = np.argmax(self.results['silhouette_scores'])
        fig.add_trace(
            go.Scatter(
                x=[k_values[max_idx]],
                y=[self.results['silhouette_scores'][max_idx]],
                mode='markers',
                name='Máximo',
                marker=dict(size=15, color='red', symbol='star'),
                showlegend=False
            ),
            row=2, col=1
        )
        
        # SUBPLOT 3: Davies-Bouldin Index
        fig.add_trace(
            go.Scatter(
                x=k_values,
                y=self.results['davies_bouldin_scores'],
                mode='lines+markers',
                name='Davies-Bouldin',
                line=dict(color='#EF553B', width=3),
                marker=dict(size=10)
            ),
            row=3, col=1
        )
        
        # Marcar el mínimo
        min_idx = np.argmin(self.results['davies_bouldin_scores'])
        fig.add_trace(
            go.Scatter(
                x=[k_values[min_idx]],
                y=[self.results['davies_bouldin_scores'][min_idx]],
                mode='markers',
                name='Mínimo',
                marker=dict(size=15, color='green', symbol='star'),
                showlegend=False
            ),
            row=3, col=1
        )
        
        # Actualizar ejes
        fig.update_xaxes(title_text="Número de Clusters (k)", row=3, col=1)
        fig.update_yaxes(title_text="Inercia (WCSS)", row=1, col=1)
        fig.update_yaxes(title_text="Score", row=2, col=1)
        fig.update_yaxes(title_text="Índice", row=3, col=1)
        
        # Layout general
        fig.update_layout(
            height=900,
            showlegend=False,
            title_text="<b>Métricas de Validación de Clusters</b>",
            title_x=0.5,
            title_font_size=20
        )
        
        return fig
    
    def get_summary_table(self) -> pd.DataFrame:
        """
        Genera tabla resumen con todas las métricas.
        
        Returns:
            DataFrame con k y todas las métricas
        """
        if not self.results:
            raise ValueError("Primero ejecuta find_optimal_clusters()")
        
        df = pd.DataFrame({
            'k (Clusters)': self.results['k_values'],
            'Inercia ↓': [f"{x:.2f}" for x in self.results['inertias']],
            'Silhouette ↑': [f"{x:.3f}" for x in self.results['silhouette_scores']],
            'Davies-Bouldin ↓': [f"{x:.3f}" for x in self.results['davies_bouldin_scores']]
        })
        
        return df


# ===============================================================================
# EJEMPLO DE USO
# ===============================================================================
if __name__ == "__main__":
    print("Este módulo debe usarse desde app_hybrid.py")
    print("Ver implementación en la interfaz de Streamlit")
