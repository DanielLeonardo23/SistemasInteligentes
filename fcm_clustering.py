"""
Módulo de clusterización usando Fuzzy C-Means (FCM).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


class FuzzyCMeans:
    """Implementación del algoritmo Fuzzy C-Means."""
    
    def __init__(self, n_clusters=3, m=2.0, max_iter=100, error=1e-6, random_state=None):
        """
        Args:
            n_clusters: número de clusters
            m: parámetro de fuzzificación (m > 1)
            max_iter: número máximo de iteraciones
            error: umbral de convergencia
            random_state: semilla para reproducibilidad
        """
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.error = error
        self.random_state = random_state
        self.centroids = None
        self.u = None  # Matriz de pertenencia
        self.data = None
        self.scaler = StandardScaler()
    
    def fit(self, data):
        """
        Entrena el modelo FCM.
        
        Args:
            data: array numpy o DataFrame con los datos
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        self.data = data.astype(float)
        n_samples, n_features = self.data.shape
        
        # Inicializar matriz de pertenencia aleatoriamente
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        self.u = np.random.rand(n_samples, self.n_clusters)
        # Normalizar para que cada fila sume 1
        self.u = self.u / np.sum(self.u, axis=1, keepdims=True)
        
        # Iterar hasta convergencia
        for iteration in range(self.max_iter):
            # Calcular centroides
            u_m = self.u ** self.m
            self.centroids = np.dot(u_m.T, self.data) / np.sum(u_m, axis=0, keepdims=True).T
            
            # Calcular distancias
            distances = np.zeros((n_samples, self.n_clusters))
            for i in range(n_samples):
                for j in range(self.n_clusters):
                    distances[i, j] = np.linalg.norm(self.data[i] - self.centroids[j])
            
            # Actualizar matriz de pertenencia
            u_new = np.zeros((n_samples, self.n_clusters))
            for i in range(n_samples):
                for j in range(self.n_clusters):
                    if distances[i, j] == 0:
                        u_new[i, j] = 1.0
                    else:
                        sum_term = 0
                        for k in range(self.n_clusters):
                            if distances[i, k] != 0:
                                sum_term += (distances[i, j] / distances[i, k]) ** (2 / (self.m - 1))
                        u_new[i, j] = 1.0 / sum_term if sum_term > 0 else 0
            
            # Verificar convergencia
            if np.linalg.norm(u_new - self.u) < self.error:
                break
            
            self.u = u_new
        
        return self
    
    def predict(self, data):
        """
        Predice la pertenencia a clusters para nuevos datos.
        
        Args:
            data: array numpy o DataFrame
        
        Returns:
            array: matriz de pertenencia
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        data = data.astype(float)
        n_samples = data.shape[0]
        u_new = np.zeros((n_samples, self.n_clusters))
        
        for i in range(n_samples):
            distances = [np.linalg.norm(data[i] - centroid) for centroid in self.centroids]
            for j in range(self.n_clusters):
                if distances[j] == 0:
                    u_new[i, j] = 1.0
                else:
                    sum_term = 0
                    for k in range(self.n_clusters):
                        if distances[k] != 0:
                            sum_term += (distances[j] / distances[k]) ** (2 / (self.m - 1))
                    u_new[i, j] = 1.0 / sum_term if sum_term > 0 else 0
        
        return u_new
    
    def get_cluster_labels(self):
        """Retorna las etiquetas de cluster (cluster con mayor pertenencia)."""
        return np.argmax(self.u, axis=1)
    
    def get_cluster_centroids(self):
        """Retorna los centroides de los clusters."""
        return self.centroids
    
    def plot_clusters_2d(self, feature1_idx=0, feature2_idx=1, feature_names=None):
        """Grafica los clusters en 2D."""
        if self.centroids is None:
            raise ValueError("El modelo debe ser entrenado primero.")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Colores para cada cluster
        colors = plt.cm.tab10(np.linspace(0, 1, self.n_clusters))
        
        # Graficar puntos de datos con colores según pertenencia
        cluster_labels = self.get_cluster_labels()
        for i in range(self.n_clusters):
            mask = cluster_labels == i
            ax.scatter(self.data[mask, feature1_idx], 
                      self.data[mask, feature2_idx],
                      c=[colors[i]], label=f'Cluster {i+1}',
                      alpha=0.6, s=50)
        
        # Graficar centroides
        ax.scatter(self.centroids[:, feature1_idx],
                  self.centroids[:, feature2_idx],
                  c='red', marker='X', s=200,
                  label='Centroides', edgecolors='black', linewidths=2)
        
        if feature_names:
            ax.set_xlabel(feature_names[feature1_idx])
            ax.set_ylabel(feature_names[feature2_idx])
        else:
            ax.set_xlabel(f'Feature {feature1_idx+1}')
            ax.set_ylabel(f'Feature {feature2_idx+1}')
        
        ax.set_title('Fuzzy C-Means Clustering')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig, ax
    
    def extract_rules_from_clusters(self, feature_names, output_var_name='rendimiento'):
        """
        Extrae reglas difusas basadas en los clusters.
        
        Args:
            feature_names: lista de nombres de las características
            output_var_name: nombre de la variable de salida
        
        Returns:
            list: lista de reglas en formato para el sistema difuso
        """
        if self.centroids is None:
            return []
        
        rules = []
        n_features = len(feature_names)
        
        # Para cada cluster, crear una regla
        for cluster_idx in range(self.n_clusters):
            centroid = self.centroids[cluster_idx]
            
            # Determinar el nivel de cada característica (Bajo, Medio, Alto)
            antecedents = {}
            for i, feature_name in enumerate(feature_names):
                # Normalizar el valor del centroide al rango [0, 1]
                # y determinar el conjunto difuso
                value = centroid[i]
                # Clasificar como Bajo, Medio o Alto basado en terciles
                if value < 0.33:
                    antecedents[feature_name] = 'Bajo'
                elif value < 0.67:
                    antecedents[feature_name] = 'Medio'
                else:
                    antecedents[feature_name] = 'Alto'
            
            # El consecuente se determina por el índice del cluster
            # Clusters con índices más altos = mejor rendimiento
            if cluster_idx < self.n_clusters / 3:
                consequent_set = 'Bajo'
            elif cluster_idx < 2 * self.n_clusters / 3:
                consequent_set = 'Medio'
            else:
                consequent_set = 'Alto'
            
            rules.append({
                'antecedents': antecedents,
                'consequent': (output_var_name, consequent_set),
                'weight': 1.0
            })
        
        return rules

