"""
===============================================================================
MÓDULO: FUZZY C-MEANS CLUSTERING
===============================================================================
Propósito: Descubrimiento automático de patrones en datos usando clustering difuso.

Rol en el pipeline:
    [CSV] → [Data Loader] → [FCM] → [Membership] → [Rules] → [Mamdani]
                             ^^^^^
                             ESTAMOS AQUÍ

Decisiones de IA en este módulo:
    1. Agrupar estudiantes con características similares
    2. Identificar perfiles de rendimiento (bajo, medio, alto)
    3. Calcular centroides que representan prototipos de cada grupo
    4. Determinar grados de pertenencia difusos (un estudiante puede
       pertenecer parcialmente a varios clusters)
    5. Extraer rangos naturales de datos para crear funciones de pertenencia

Diferencia con K-Means:
    - K-Means: Cada punto pertenece 100% a un cluster
    - FCM: Cada punto tiene grados de pertenencia a TODOS los clusters (difuso)

===============================================================================
"""

import numpy as np
from typing import Tuple, Dict, List
from sklearn.preprocessing import StandardScaler


class FuzzyCMeansClusterer:
    """
    Implementación de Fuzzy C-Means para descubrimiento de patrones.

    Este es el CEREBRO DE APRENDIZAJE del sistema. Analiza los datos reales
    de estudiantes y descubre automáticamente:
    - ¿Cuántos grupos naturales existen?
    - ¿Qué características definen cada grupo?
    - ¿Dónde están los límites entre "bajo", "medio" y "alto"?

    El sistema NO usa valores arbitrarios. Todo se aprende de los datos.
    """

    def __init__(self, n_clusters: int = 3, m: float = 2.0,
                 max_iter: int = 150, error: float = 1e-6, random_state: int = 42):
        """
        Inicializa el clusterizador FCM.

        Args:
            n_clusters: Número de clusters (típicamente 3: Bajo, Medio, Alto)
            m: Parámetro de fuzzificación (m > 1)
               - m cercano a 1: más parecido a K-Means (asignaciones duras)
               - m = 2: balance estándar (recomendado)
               - m > 2: asignaciones más difusas
            max_iter: Máximo de iteraciones
            error: Umbral de convergencia
            random_state: Semilla para reproducibilidad
        """
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.error = error
        self.random_state = random_state

        # Resultados del clustering
        self.centroids = None          # Centroides de cada cluster
        self.u = None                  # Matriz de pertenencia difusa
        self.data = None              # Datos originales
        self.data_normalized = None   # Datos normalizados
        self.scaler = StandardScaler()
        self.feature_names = None
        self.n_iterations = 0         # Número de iteraciones hasta convergencia

        # Información adicional para generación de reglas
        self.cluster_stats = None     # Estadísticas por cluster

    def fit(self, data: np.ndarray, feature_names: List[str]) -> 'FuzzyCMeansClusterer':
        """
        Entrena el modelo FCM con los datos.

        FLUJO DEL ALGORITMO:
        1. Normalizar datos (evitar que variables con rangos grandes dominen)
        2. Inicializar matriz de pertenencia aleatoriamente
        3. Iterar hasta convergencia:
           a) Calcular centroides basados en pertenencias actuales
           b) Recalcular distancias de cada punto a cada centroide
           c) Actualizar pertenencias basadas en distancias
        4. Calcular estadísticas de clusters para generación de reglas

        Args:
            data: Array numpy con features (filas=muestras, columnas=features)
            feature_names: Nombres de las features

        Returns:
            self (patrón scikit-learn)
        """
        self.feature_names = feature_names

        # PASO 1: Normalización
        # DECISIÓN DE IA: Normalizar para que todas las variables tengan
        # la misma importancia en el cálculo de distancias
        self.data_normalized = self.scaler.fit_transform(data)
        self.data = data
        n_samples, n_features = self.data_normalized.shape

        print(f"\n{'='*70}")
        print(f"INICIANDO FUZZY C-MEANS CLUSTERING")
        print(f"{'='*70}")
        print(f"Muestras: {n_samples}")
        print(f"Features: {n_features} → {feature_names}")
        print(f"Clusters objetivo: {self.n_clusters}")
        print(f"Parámetro m (fuzziness): {self.m}")

        # PASO 2: Inicialización de matriz de pertenencia
        np.random.seed(self.random_state)
        self.u = np.random.rand(n_samples, self.n_clusters)
        # Normalizar: cada fila debe sumar 1 (restricción difusa)
        self.u = self.u / np.sum(self.u, axis=1, keepdims=True)

        # PASO 3: Iteración hasta convergencia
        for iteration in range(self.max_iter):
            u_old = self.u.copy()

            # 3a) Calcular centroides
            # Centroide = promedio ponderado de puntos, donde los pesos
            # son las pertenencias elevadas a la potencia m
            u_m = self.u ** self.m
            self.centroids = np.dot(u_m.T, self.data_normalized) / np.sum(u_m, axis=0, keepdims=True).T

            # 3b) Calcular distancias euclideas
            distances = self._calculate_distances(self.data_normalized, self.centroids)

            # 3c) Actualizar matriz de pertenencia
            self.u = self._update_membership(distances)

            # Verificar convergencia
            change = np.linalg.norm(self.u - u_old)
            if change < self.error:
                self.n_iterations = iteration + 1
                print(f"✓ Convergencia alcanzada en {self.n_iterations} iteraciones")
                break
        else:
            self.n_iterations = self.max_iter
            print(f"⚠ Alcanzado máximo de iteraciones ({self.max_iter})")

        # PASO 4: Desnormalizar centroides para interpretación
        self.centroids_original = self.scaler.inverse_transform(self.centroids)

        # PASO 5: Calcular estadísticas de clusters
        self._calculate_cluster_statistics()

        print(f"\n{'='*70}")
        print(f"CLUSTERING COMPLETADO")
        print(f"{'='*70}")
        self._print_cluster_summary()

        return self

    def _calculate_distances(self, data: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """
        Calcula distancias euclídeas entre cada punto y cada centroide.

        Args:
            data: Array de datos (n_samples x n_features)
            centroids: Array de centroides (n_clusters x n_features)

        Returns:
            Matriz de distancias (n_samples x n_clusters)
        """
        n_samples = data.shape[0]
        distances = np.zeros((n_samples, self.n_clusters))

        for i in range(n_samples):
            for j in range(self.n_clusters):
                distances[i, j] = np.linalg.norm(data[i] - centroids[j])

        return distances

    def _update_membership(self, distances: np.ndarray) -> np.ndarray:
        """
        Actualiza la matriz de pertenencia basada en distancias.

        FÓRMULA DE FCM:
        u[i,j] = 1 / Σ_k (d[i,j] / d[i,k])^(2/(m-1))

        Donde:
        - u[i,j] = pertenencia del punto i al cluster j
        - d[i,j] = distancia del punto i al centroide j

        DECISIÓN DE IA: Si un punto está exactamente en un centroide
        (distancia = 0), su pertenencia a ese cluster es 1.0

        Args:
            distances: Matriz de distancias

        Returns:
            Nueva matriz de pertenencia
        """
        n_samples = distances.shape[0]
        u_new = np.zeros((n_samples, self.n_clusters))

        for i in range(n_samples):
            for j in range(self.n_clusters):
                # Caso especial: punto exactamente en centroide
                if distances[i, j] == 0:
                    u_new[i, j] = 1.0
                    continue

                # Fórmula general de FCM
                sum_term = 0
                for k in range(self.n_clusters):
                    if distances[i, k] != 0:
                        sum_term += (distances[i, j] / distances[i, k]) ** (2 / (self.m - 1))

                u_new[i, j] = 1.0 / sum_term if sum_term > 0 else 0

        return u_new

    def _calculate_cluster_statistics(self):
        """
        Calcula estadísticas detalladas de cada cluster.

        DECISIÓN DE IA: Estas estadísticas se usan para:
        1. Generar funciones de pertenencia automáticamente
        2. Definir rangos de "Bajo", "Medio", "Alto"
        3. Crear reglas IF-THEN inteligentes
        """
        self.cluster_stats = []

        cluster_labels = self.get_cluster_labels()

        for cluster_idx in range(self.n_clusters):
            # Obtener puntos que pertenecen principalmente a este cluster
            mask = cluster_labels == cluster_idx
            cluster_data = self.data[mask]

            if len(cluster_data) == 0:
                continue

            stats = {
                'cluster_id': cluster_idx,
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(self.data) * 100,
                'centroid': self.centroids_original[cluster_idx],
                'feature_stats': {}
            }

            # Estadísticas por feature
            for feat_idx, feat_name in enumerate(self.feature_names):
                feat_values = cluster_data[:, feat_idx]
                stats['feature_stats'][feat_name] = {
                    'min': float(np.min(feat_values)),
                    'max': float(np.max(feat_values)),
                    'mean': float(np.mean(feat_values)),
                    'std': float(np.std(feat_values)),
                    'q25': float(np.percentile(feat_values, 25)),
                    'q50': float(np.percentile(feat_values, 50)),
                    'q75': float(np.percentile(feat_values, 75))
                }

            self.cluster_stats.append(stats)

    def get_cluster_labels(self) -> np.ndarray:
        """
        Obtiene etiquetas de cluster (cluster con mayor pertenencia).

        Returns:
            Array con índice del cluster dominante para cada muestra
        """
        return np.argmax(self.u, axis=1)

    def get_centroids(self) -> np.ndarray:
        """
        Obtiene centroides en escala original (desnormalizados).

        Returns:
            Array de centroides (n_clusters x n_features)
        """
        return self.centroids_original

    def get_membership_matrix(self) -> np.ndarray:
        """
        Obtiene matriz de pertenencia difusa.

        Returns:
            Matriz U (n_samples x n_clusters)
        """
        return self.u

    def get_cluster_statistics(self) -> List[Dict]:
        """
        Obtiene estadísticas detalladas de cada cluster.

        Returns:
            Lista de diccionarios con estadísticas por cluster
        """
        return self.cluster_stats

    def _print_cluster_summary(self):
        """Imprime resumen de clusters descubiertos."""
        print("\nClusters descubiertos:")
        print("-" * 70)

        for stats in self.cluster_stats:
            print(f"\n🔹 Cluster {stats['cluster_id'] + 1}:")
            print(f"   Estudiantes: {stats['size']} ({stats['percentage']:.1f}%)")
            print(f"   Centroide:")

            for feat_name, centroid_val in zip(self.feature_names, stats['centroid']):
                print(f"      {feat_name:15s}: {centroid_val:6.2f}")


# ===============================================================================
# EJEMPLO DE USO
# ===============================================================================
if __name__ == "__main__":
    # Datos de ejemplo
    data = np.random.rand(100, 3) * 100
    feature_names = ['studytime', 'attendance', 'english']

    # Crear y entrenar FCM
    fcm = FuzzyCMeansClusterer(n_clusters=3, m=2.0)
    fcm.fit(data, feature_names)

    # Obtener resultados
    labels = fcm.get_cluster_labels()
    centroids = fcm.get_centroids()
    stats = fcm.get_cluster_statistics()

    print(f"\nEtiquetas: {labels[:10]}")
    print(f"Centroides shape: {centroids.shape}")
