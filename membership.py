"""
===============================================================================
MÓDULO: MEMBERSHIP FUNCTION GENERATOR
===============================================================================
Propósito: Generación automática de funciones de pertenencia difusas basadas
           en los clusters descubiertos por FCM.

Rol en el pipeline:
    [CSV] → [Data Loader] → [FCM] → [MEMBERSHIP] → [Rules] → [Mamdani]
                                     ^^^^^^^^^^^^^
                                     ESTAMOS AQUÍ

Decisiones de IA en este módulo:
    1. Convertir centroides numéricos de FCM en conjuntos difusos lingüísticos
    2. Determinar automáticamente los límites de "Bajo", "Medio", "Alto"
    3. Calcular parámetros óptimos (a, b, c, d) para funciones triangulares
       y trapezoidales
    4. Generar funciones de pertenencia para TODAS las variables del sistema

Innovación clave:
    - NO usamos rangos arbitrarios (ej: 0-33 = Bajo, 33-66 = Medio)
    - Los rangos se APRENDEN de los datos reales
    - Las funciones reflejan la distribución REAL de los estudiantes

===============================================================================
"""

import numpy as np
from typing import Dict, List, Tuple


class MembershipFunction:
    """Clase base para funciones de pertenencia."""

    def __init__(self, name: str, params: Dict):
        self.name = name
        self.params = params

    def evaluate(self, x):
        """Evalúa el grado de pertenencia para un valor x."""
        raise NotImplementedError


class TriangularMF(MembershipFunction):
    """Función de pertenencia triangular."""

    def __init__(self, name: str, a: float, b: float, c: float):
        """
        Parámetros:
            a: punto izquierdo (inicio)
            b: punto central (pico, μ=1)
            c: punto derecho (fin)
        """
        super().__init__(name, {'a': a, 'b': b, 'c': c})
        self.a = a
        self.b = b
        self.c = c

    def evaluate(self, x):
        """Evalúa la función triangular."""
        x = np.asarray(x, dtype=float)
        result = np.zeros_like(x)

        # Zona izquierda (a <= x < b)
        mask1 = (x >= self.a) & (x < self.b)
        if self.b != self.a:
            result[mask1] = (x[mask1] - self.a) / (self.b - self.a)

        # Punto máximo (x == b)
        mask2 = (x == self.b)
        result[mask2] = 1.0

        # Zona derecha (b < x <= c)
        mask3 = (x > self.b) & (x <= self.c)
        if self.c != self.b:
            result[mask3] = (self.c - x[mask3]) / (self.c - self.b)

        return result


class TrapezoidalMF(MembershipFunction):
    """Función de pertenencia trapezoidal."""

    def __init__(self, name: str, a: float, b: float, c: float, d: float):
        """
        Parámetros:
            a: punto izquierdo (inicio)
            b: inicio de meseta (μ=1)
            c: fin de meseta (μ=1)
            d: punto derecho (fin)
        """
        super().__init__(name, {'a': a, 'b': b, 'c': c, 'd': d})
        self.a = a
        self.b = b
        self.c = c
        self.d = d

    def evaluate(self, x):
        """Evalúa la función trapezoidal."""
        x = np.asarray(x, dtype=float)
        result = np.zeros_like(x)

        # Zona izquierda (a <= x < b)
        mask1 = (x >= self.a) & (x < self.b)
        if self.b != self.a:
            result[mask1] = (x[mask1] - self.a) / (self.b - self.a)

        # Meseta (b <= x <= c)
        mask2 = (x >= self.b) & (x <= self.c)
        result[mask2] = 1.0

        # Zona derecha (c < x <= d)
        mask3 = (x > self.c) & (x <= self.d)
        if self.d != self.c:
            result[mask3] = (self.d - x[mask3]) / (self.d - self.c)

        return result


class FuzzyVariable:
    """Variable difusa con sus funciones de pertenencia."""

    def __init__(self, name: str, min_val: float, max_val: float):
        self.name = name
        self.min_val = min_val
        self.max_val = max_val
        self.membership_functions = {}

    def add_membership_function(self, name: str, mf: MembershipFunction):
        """Añade una función de pertenencia."""
        self.membership_functions[name] = mf

    def fuzzify(self, value: float) -> Dict[str, float]:
        """
        Fuzzifica un valor crisp.

        Args:
            value: Valor numérico

        Returns:
            Diccionario {conjunto_difuso: grado_pertenencia}
        """
        result = {}
        for mf_name, mf in self.membership_functions.items():
            result[mf_name] = float(mf.evaluate(value))
        return result


class MembershipFunctionGenerator:
    """
    Generador automático de funciones de pertenencia basado en clusters FCM.

    Este es el TRADUCTOR del sistema: convierte números de clusters
    a lenguaje difuso humano ("Bajo", "Medio", "Alto").
    """

    def __init__(self):
        self.fuzzy_variables = {}

    def generate_from_fcm(self, fcm_model, target_range: Tuple[float, float] = (0, 100)) -> Dict[str, FuzzyVariable]:
        """
        Genera funciones de pertenencia automáticamente desde modelo FCM.

        PROCESO:
        1. Obtener centroides de FCM
        2. Ordenar clusters por valor promedio (Bajo → Medio → Alto)
        3. Para cada variable:
           a) Extraer estadísticas de cada cluster
           b) Calcular parámetros de funciones triangulares/trapezoidales
           c) Usar trapezoidales en extremos, triangulares en medio
        4. Crear variable de salida (rendimiento) con 5 conjuntos

        Args:
            fcm_model: Modelo FCM ya entrenado
            target_range: Rango de la variable objetivo

        Returns:
            Diccionario {nombre_variable: FuzzyVariable}
        """
        print(f"\n{'='*70}")
        print(f"GENERANDO FUNCIONES DE PERTENENCIA DESDE FCM")
        print(f"{'='*70}")

        centroids = fcm_model.get_centroids()
        cluster_stats = fcm_model.get_cluster_statistics()
        feature_names = fcm_model.feature_names

        # DECISIÓN DE IA: Ordenar clusters por rendimiento promedio
        # Esto asegura que Cluster 0 = Bajo, Cluster 1 = Medio, Cluster 2 = Alto
        cluster_order = self._order_clusters_by_performance(centroids, feature_names)

        print(f"\nOrden de clusters (por rendimiento):")
        print(f"  Bajo   → Cluster {cluster_order[0]}")
        print(f"  Medio  → Cluster {cluster_order[1]}")
        print(f"  Alto   → Cluster {cluster_order[2]}")

        # Generar funciones para cada variable de entrada
        for feat_idx, feat_name in enumerate(feature_names):
            print(f"\n→ Generando funciones para: {feat_name}")

            # Extraer valores de centroides para esta feature
            centroid_values = [centroids[cluster_order[i], feat_idx] for i in range(len(cluster_order))]

            # Extraer rangos de datos reales
            feature_stats = [cluster_stats[cluster_order[i]]['feature_stats'][feat_name]
                           for i in range(len(cluster_order))]

            # Determinar rango global de la variable
            global_min = min(stats['min'] for stats in feature_stats)
            global_max = max(stats['max'] for stats in feature_stats)

            # Crear variable difusa
            fuzzy_var = FuzzyVariable(feat_name, global_min, global_max)

            # DECISIÓN DE IA: Generar funciones de pertenencia dinámicamente
            # Soporta 2, 3, 4, 5+ clusters automáticamente
            mf_funcs = self._create_membership_functions_dynamic(
                feat_name, centroid_values, feature_stats, global_min, global_max
            )

            for mf_name, mf in mf_funcs.items():
                fuzzy_var.add_membership_function(mf_name, mf)
                print(f"   ✓ {mf_name}: {mf.params}")

            self.fuzzy_variables[feat_name] = fuzzy_var

        # Generar variable de salida (rendimiento) con 5 conjuntos
        print(f"\n→ Generando funciones para: rendimiento (OUTPUT)")
        output_var = self._create_output_variable(target_range)
        self.fuzzy_variables['rendimiento'] = output_var

        print(f"\n{'='*70}")
        print(f"FUNCIONES DE PERTENENCIA GENERADAS: {len(self.fuzzy_variables)} variables")
        print(f"{'='*70}")

        return self.fuzzy_variables

    def _order_clusters_by_performance(self, centroids: np.ndarray, feature_names: List[str]) -> List[int]:
        """
        Ordena clusters por rendimiento académico promedio.

        DECISIÓN DE IA: Asume que el rendimiento está correlacionado
        con el promedio de todas las features.

        Args:
            centroids: Centroides de FCM
            feature_names: Nombres de features

        Returns:
            Lista de índices ordenados [bajo, medio, alto]
        """
        avg_values = np.mean(centroids, axis=1)
        return list(np.argsort(avg_values))

    def _create_membership_functions_dynamic(
        self,
        var_name: str,
        centroid_values: List[float],
        feature_stats: List[Dict],
        global_min: float,
        global_max: float
    ) -> Dict[str, MembershipFunction]:
        """
        Crea funciones de pertenencia dinámicamente para CUALQUIER número de clusters.
        
        SOPORTA:
        - 2 clusters: Bajo, Alto
        - 3 clusters: Bajo, Medio, Alto
        - 4 clusters: Muy_Bajo, Bajo, Medio, Alto
        - 5+ clusters: Muy_Bajo, Bajo, Medio, Alto, Muy_Alto, ...
        
        ESTRATEGIA:
        - Primer conjunto: Trapezoidal (meseta en valores bajos)
        - Conjuntos intermedios: Triangular (picos en centroides)
        - Último conjunto: Trapezoidal (meseta en valores altos)
        - Solapamiento del 35% entre conjuntos adyacentes
        
        Args:
            var_name: Nombre de la variable
            centroid_values: Lista de centroides ordenados [bajo → alto]
            feature_stats: Estadísticas por cluster
            global_min, global_max: Rangos globales
            
        Returns:
            Diccionario de funciones de pertenencia
        """
        n_clusters = len(centroid_values)
        overlap_factor = 0.35  # 35% de solapamiento académico
        
        # Mapeo de número de clusters a etiquetas
        label_mapping = {
            2: ['Bajo', 'Alto'],
            3: ['Bajo', 'Medio', 'Alto'],
            4: ['Muy_Bajo', 'Bajo', 'Medio', 'Alto'],
            5: ['Muy_Bajo', 'Bajo', 'Medio', 'Alto', 'Muy_Alto']
        }
        
        # Si hay más de 5 clusters, extender etiquetas
        if n_clusters <= 5:
            labels = label_mapping[n_clusters]
        else:
            labels = ['Muy_Bajo', 'Bajo', 'Medio', 'Alto', 'Muy_Alto']
            for i in range(n_clusters - 5):
                labels.append(f'Nivel_{i+6}')
        
        mf_dict = {}
        
        for i, (centroid, label) in enumerate(zip(centroid_values, labels)):
            if i == 0:
                # PRIMER CONJUNTO: Trapezoidal (meseta a la izquierda)
                if n_clusters == 1:
                    # Caso especial: solo 1 cluster
                    mf = TrapezoidalMF(
                        f"{var_name}_{label}",
                        a=global_min,
                        b=global_min,
                        c=global_max,
                        d=global_max
                    )
                else:
                    next_centroid = centroid_values[i + 1]
                    dist = next_centroid - centroid
                    punto_medio = (centroid + next_centroid) / 2
                    d_expandido = punto_medio + (dist * overlap_factor)
                    
                    mf = TrapezoidalMF(
                        f"{var_name}_{label}",
                        a=global_min,
                        b=global_min,
                        c=centroid,
                        d=d_expandido
                    )
                    
            elif i == n_clusters - 1:
                # ÚLTIMO CONJUNTO: Trapezoidal (meseta a la derecha)
                prev_centroid = centroid_values[i - 1]
                dist = centroid - prev_centroid
                punto_medio = (prev_centroid + centroid) / 2
                a_expandido = punto_medio - (dist * overlap_factor)
                
                mf = TrapezoidalMF(
                    f"{var_name}_{label}",
                    a=a_expandido,
                    b=centroid,
                    c=global_max,
                    d=global_max
                )
                
            else:
                # CONJUNTOS INTERMEDIOS: Triangular
                prev_centroid = centroid_values[i - 1]
                next_centroid = centroid_values[i + 1]
                
                dist_prev = centroid - prev_centroid
                dist_next = next_centroid - centroid
                
                punto_medio_prev = (prev_centroid + centroid) / 2
                punto_medio_next = (centroid + next_centroid) / 2
                
                a_expandido = punto_medio_prev - (dist_prev * overlap_factor)
                c_expandido = punto_medio_next + (dist_next * overlap_factor)
                
                mf = TriangularMF(
                    f"{var_name}_{label}",
                    a=a_expandido,
                    b=centroid,
                    c=c_expandido
                )
            
            mf_dict[label] = mf
        
        return mf_dict

    def _create_membership_functions_3sets(
        self,
        var_name: str,
        centroid_values: List[float],
        feature_stats: List[Dict],
        global_min: float,
        global_max: float
    ) -> Dict[str, MembershipFunction]:
        """
        Crea funciones de pertenencia para 3 conjuntos (Bajo, Medio, Alto).

        ESTRATEGIA:
        - Bajo: Trapezoidal (meseta en valores muy bajos)
        - Medio: Triangular (pico en centroide medio)
        - Alto: Trapezoidal (meseta en valores muy altos)

        Los parámetros se calculan basándose en:
        - Centroides de clusters
        - Cuartiles de datos (Q25, Q50, Q75)
        - Rangos globales

        Args:
            var_name: Nombre de la variable
            centroid_values: [centroid_bajo, centroid_medio, centroid_alto]
            feature_stats: Estadísticas por cluster
            global_min, global_max: Rangos globales

        Returns:
            Diccionario de funciones de pertenencia
        """
        c_bajo, c_medio, c_alto = centroid_values

        # DECISIÓN DE IA MEJORADA: Ampliar funciones con solapamiento del 35%
        # Esto es académicamente correcto y evita "zonas muertas"
        # donde los valores tienen membresías muy bajas
        
        overlap_factor = 0.35  # 35% de solapamiento (estándar académico)
        
        # Calcular distancias entre centroides
        dist_bajo_medio = c_medio - c_bajo
        dist_medio_alto = c_alto - c_medio
        
        # Expandir límites para crear solapamiento
        # BAJO: Trapezoidal expandido hacia la derecha
        punto_medio_bajo_medio = (c_bajo + c_medio) / 2
        d_bajo_expandido = punto_medio_bajo_medio + (dist_bajo_medio * overlap_factor)

        mf_bajo = TrapezoidalMF(
            f"{var_name}_Bajo",
            a=global_min,
            b=global_min,
            c=c_bajo,
            d=d_bajo_expandido  # Expandido
        )

        # MEDIO: Triangular expandido en ambas direcciones
        punto_medio_medio_alto = (c_medio + c_alto) / 2
        a_medio_expandido = punto_medio_bajo_medio - (dist_bajo_medio * overlap_factor)
        c_medio_expandido = punto_medio_medio_alto + (dist_medio_alto * overlap_factor)

        mf_medio = TriangularMF(
            f"{var_name}_Medio",
            a=a_medio_expandido,  # Expandido hacia la izquierda
            b=c_medio,
            c=c_medio_expandido   # Expandido hacia la derecha
        )

        # ALTO: Trapezoidal expandido hacia la izquierda
        a_alto_expandido = punto_medio_medio_alto - (dist_medio_alto * overlap_factor)
        
        mf_alto = TrapezoidalMF(
            f"{var_name}_Alto",
            a=a_alto_expandido,  # Expandido
            b=c_alto,
            c=global_max,
            d=global_max
        )

        return {
            'Bajo': mf_bajo,
            'Medio': mf_medio,
            'Alto': mf_alto
        }

    def _create_output_variable(self, target_range: Tuple[float, float]) -> FuzzyVariable:
        """
        Crea variable de salida (rendimiento) con 5 conjuntos difusos.

        DECISIÓN DE IA: Usar 5 conjuntos para más granularidad en la salida:
        - Muy_Bajo
        - Bajo
        - Medio
        - Alto
        - Muy_Alto

        Args:
            target_range: (min, max) del rendimiento

        Returns:
            FuzzyVariable configurada
        """
        min_val, max_val = target_range
        output_var = FuzzyVariable('rendimiento', min_val, max_val)

        # Calcular puntos de división
        step = (max_val - min_val) / 6

        # Muy Bajo: Trapezoidal
        output_var.add_membership_function('Muy_Bajo', TrapezoidalMF(
            'rendimiento_Muy_Bajo',
            a=min_val,
            b=min_val,
            c=min_val + step,
            d=min_val + 2*step
        ))

        # Bajo: Triangular
        output_var.add_membership_function('Bajo', TriangularMF(
            'rendimiento_Bajo',
            a=min_val + step,
            b=min_val + 2*step,
            c=min_val + 3*step
        ))

        # Medio: Triangular
        output_var.add_membership_function('Medio', TriangularMF(
            'rendimiento_Medio',
            a=min_val + 2*step,
            b=min_val + 3*step,
            c=min_val + 4*step
        ))

        # Alto: Triangular
        output_var.add_membership_function('Alto', TriangularMF(
            'rendimiento_Alto',
            a=min_val + 3*step,
            b=min_val + 4*step,
            c=min_val + 5*step
        ))

        # Muy Alto: Trapezoidal
        output_var.add_membership_function('Muy_Alto', TrapezoidalMF(
            'rendimiento_Muy_Alto',
            a=min_val + 4*step,
            b=min_val + 5*step,
            c=max_val,
            d=max_val
        ))

        print(f"   ✓ Muy_Bajo: [0, 0, {min_val + step:.1f}, {min_val + 2*step:.1f}]")
        print(f"   ✓ Bajo: [{min_val + step:.1f}, {min_val + 2*step:.1f}, {min_val + 3*step:.1f}]")
        print(f"   ✓ Medio: [{min_val + 2*step:.1f}, {min_val + 3*step:.1f}, {min_val + 4*step:.1f}]")
        print(f"   ✓ Alto: [{min_val + 3*step:.1f}, {min_val + 4*step:.1f}, {min_val + 5*step:.1f}]")
        print(f"   ✓ Muy_Alto: [{min_val + 4*step:.1f}, {min_val + 5*step:.1f}, {max_val:.1f}, {max_val:.1f}]")

        return output_var

    def get_fuzzy_variable(self, name: str) -> FuzzyVariable:
        """Obtiene una variable difusa por nombre."""
        return self.fuzzy_variables.get(name)

    def get_all_variables(self) -> Dict[str, FuzzyVariable]:
        """Obtiene todas las variables difusas."""
        return self.fuzzy_variables


# ===============================================================================
# EJEMPLO DE USO
# ===============================================================================
if __name__ == "__main__":
    print("Este módulo debe usarse con un modelo FCM entrenado.")
    print("Ver app.py para ejemplo completo del pipeline.")
