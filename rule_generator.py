"""
===============================================================================
MÓDULO: FUZZY RULE GENERATOR
===============================================================================
Propósito: Extracción automática de reglas IF-THEN desde clusters FCM.

Rol en el pipeline:
    [CSV] → [Data Loader] → [FCM] → [Membership] → [RULES] → [Mamdani]
                                                    ^^^^^^^
                                                    ESTAMOS AQUÍ

Decisiones de IA en este módulo:
    1. Analizar centroides de cada cluster
    2. Determinar qué conjunto difuso (Bajo/Medio/Alto) representa cada feature
    3. Mapear clusters a niveles de rendimiento
    4. Generar reglas IF-THEN automáticamente
    5. Calcular pesos de reglas basados en tamaño del cluster

Innovación clave:
    - Las reglas NO son escritas manualmente por humanos
    - Se DESCUBREN automáticamente de los patrones en los datos
    - Cada regla representa un perfil real de estudiantes

Ejemplo de regla generada:
    IF studytime=Alto AND attendance=Alto AND english=Alto
    THEN rendimiento=Muy_Alto (weight=0.85)

===============================================================================
"""

import numpy as np
from typing import List, Dict, Tuple


class FuzzyRule:
    """Regla difusa IF-THEN."""

    def __init__(self, antecedents: Dict[str, str],
                 consequent: Tuple[str, str], weight: float = 1.0):
        """
        Args:
            antecedents: Diccionario {variable: conjunto_difuso}
                        Ej: {'studytime': 'Alto', 'attendance': 'Medio'}
            consequent: Tupla (variable_salida, conjunto_difuso)
                       Ej: ('rendimiento', 'Alto')
            weight: Peso de la regla (0-1), típicamente basado en
                   el tamaño del cluster
        """
        self.antecedents = antecedents
        self.consequent = consequent
        self.weight = weight

    def __str__(self):
        """Representación en texto."""
        antecedents_str = " AND ".join([f"{var}={fuzzy_set}"
                                       for var, fuzzy_set in self.antecedents.items()])
        consequent_str = f"{self.consequent[0]}={self.consequent[1]}"
        return f"IF {antecedents_str} THEN {consequent_str} (weight={self.weight:.3f})"

    def to_dict(self) -> Dict:
        """Convierte la regla a diccionario."""
        return {
            'antecedents': self.antecedents,
            'consequent': self.consequent,
            'weight': self.weight
        }


class RuleGenerator:
    """
    Generador automático de reglas difusas desde clusters FCM.

    Este es el EXTRACTOR DE CONOCIMIENTO del sistema. Convierte
    patrones numéricos descubiertos por FCM en reglas lingüísticas
    comprensibles por humanos.
    """

    def __init__(self):
        self.rules = []
        self.cluster_to_fuzzy_mapping = {}

    def generate_from_fcm(self, fcm_model, fuzzy_variables: Dict,
                         output_var_name: str = 'rendimiento') -> List[FuzzyRule]:
        """
        Genera reglas difusas automáticamente desde modelo FCM.

        PROCESO:
        1. Obtener centroides y estadísticas de clusters
        2. Ordenar clusters por nivel de rendimiento (Bajo → Alto)
        3. Para cada cluster:
           a) Analizar cada feature del centroide
           b) Clasificar como Bajo/Medio/Alto usando funciones de pertenencia
           c) Determinar nivel de rendimiento del cluster
           d) Crear regla IF-THEN
           e) Calcular peso basado en tamaño del cluster

        Args:
            fcm_model: Modelo FCM entrenado
            fuzzy_variables: Diccionario de variables difusas
            output_var_name: Nombre de variable de salida

        Returns:
            Lista de reglas difusas
        """
        print(f"\n{'='*70}")
        print(f"GENERANDO REGLAS DIFUSAS DESDE FCM")
        print(f"{'='*70}")

        centroids = fcm_model.get_centroids()
        cluster_stats = fcm_model.get_cluster_statistics()
        feature_names = fcm_model.feature_names
        n_clusters = fcm_model.n_clusters

        # DECISIÓN DE IA: Ordenar clusters por rendimiento
        cluster_order = self._order_clusters_by_performance(centroids, feature_names)

        # Mapear índices de cluster a niveles de rendimiento
        output_fuzzy_sets = self._map_clusters_to_output(n_clusters)

        print(f"\nMapeo de clusters a rendimiento:")
        for cluster_idx, output_set in zip(cluster_order, output_fuzzy_sets):
            print(f"  Cluster {cluster_idx} → {output_set}")

        # Generar reglas
        self.rules = []

        for i, cluster_idx in enumerate(cluster_order):
            print(f"\n→ Generando regla para Cluster {cluster_idx}:")

            # Obtener estadísticas del cluster
            stats = cluster_stats[cluster_idx]
            centroid = centroids[cluster_idx]

            # DECISIÓN DE IA: Clasificar cada feature del centroide
            antecedents = self._classify_centroid_features(
                centroid, feature_names, fuzzy_variables
            )

            # DECISIÓN DE IA: Determinar consecuente basado en orden del cluster
            consequent = (output_var_name, output_fuzzy_sets[i])

            # DECISIÓN DE IA: Peso basado en porcentaje del cluster
            # Clusters más grandes tienen más influencia
            weight = min(stats['percentage'] / 100.0 * 3, 1.0)  # Normalizar a [0, 1]

            # Crear regla
            rule = FuzzyRule(antecedents, consequent, weight)
            self.rules.append(rule)

            print(f"   {rule}")

        # DECISIÓN DE IA: Generar reglas adicionales para casos extremos
        extreme_rules = self._generate_extreme_case_rules(
            fuzzy_variables, output_var_name, feature_names
        )
        self.rules.extend(extreme_rules)

        print(f"\n{'='*70}")
        print(f"REGLAS GENERADAS: {len(self.rules)} reglas totales")
        print(f"  - {n_clusters} reglas desde clusters")
        print(f"  - {len(extreme_rules)} reglas de casos extremos")
        print(f"{'='*70}")

        return self.rules

    def _order_clusters_by_performance(self, centroids: np.ndarray,
                                      feature_names: List[str]) -> List[int]:
        """
        Ordena clusters por rendimiento académico estimado.

        DECISIÓN DE IA: El rendimiento se estima como el promedio
        de todas las features del centroide.

        Args:
            centroids: Centroides de clusters
            feature_names: Nombres de features

        Returns:
            Lista de índices ordenados [bajo, medio, alto, ...]
        """
        avg_values = np.mean(centroids, axis=1)
        return list(np.argsort(avg_values))

    def _map_clusters_to_output(self, n_clusters: int) -> List[str]:
        """
        Mapea número de clusters a conjuntos difusos de salida.
        
        DECISIÓN DE IA (actualizada para coincidir con membership.py):
        - 2 clusters: Bajo, Alto
        - 3 clusters: Bajo, Medio, Muy_Alto
        - 4 clusters: Muy_Bajo, Bajo, Medio, Alto
        - 5+ clusters: Muy_Bajo, Bajo, Medio, Alto, Muy_Alto
        
        Args:
            n_clusters: Número de clusters
            
        Returns:
            Lista de conjuntos difusos de salida
        """
        if n_clusters == 2:
            return ['Bajo', 'Alto']
        elif n_clusters == 3:
            return ['Bajo', 'Medio', 'Muy_Alto']
        elif n_clusters == 4:
            return ['Muy_Bajo', 'Bajo', 'Medio', 'Alto']
        else:  # 5 o más
            result = ['Muy_Bajo', 'Bajo', 'Medio', 'Alto', 'Muy_Alto']
            # Si hay más de 5, añadir niveles adicionales
            for i in range(n_clusters - 5):
                result.append(f'Nivel_{i+6}')
            return result

    def _classify_centroid_features(self, centroid: np.ndarray,
                                    feature_names: List[str],
                                    fuzzy_variables: Dict) -> Dict[str, str]:
        """
        Clasifica cada feature del centroide en su conjunto difuso.

        DECISIÓN DE IA: Para cada valor del centroide, determinar
        a qué conjunto difuso pertenece más (Bajo, Medio o Alto).

        Args:
            centroid: Array con valores del centroide
            feature_names: Nombres de features
            fuzzy_variables: Variables difusas

        Returns:
            Diccionario {feature: conjunto_difuso}
        """
        antecedents = {}

        for feat_idx, feat_name in enumerate(feature_names):
            value = centroid[feat_idx]

            # Obtener variable difusa
            fuzzy_var = fuzzy_variables.get(feat_name)
            if fuzzy_var is None:
                continue

            # Fuzzificar el valor del centroide
            memberships = fuzzy_var.fuzzify(value)

            # DECISIÓN DE IA: Elegir el conjunto con mayor grado de pertenencia
            max_membership = max(memberships.values())
            fuzzy_set = [name for name, val in memberships.items()
                        if val == max_membership][0]

            antecedents[feat_name] = fuzzy_set

            print(f"     {feat_name}={value:.2f} → {fuzzy_set} (μ={max_membership:.3f})")

        return antecedents

    def _generate_extreme_case_rules(self, fuzzy_variables: Dict,
                                     output_var_name: str,
                                     feature_names: List[str]) -> List[FuzzyRule]:
        """
        Genera reglas para casos extremos y combinaciones importantes.

        DECISIÓN DE IA MEJORADA: Generar reglas más flexibles que consideren
        combinaciones parciales de variables, no solo todas juntas.

        Esto permite que las reglas se activen más fácilmente y el sistema
        sea más útil en situaciones reales.

        Args:
            fuzzy_variables: Variables difusas
            output_var_name: Nombre de variable de salida
            feature_names: Nombres de features

        Returns:
            Lista de reglas extremas y combinadas
        """
        extreme_rules = []

        print(f"\n→ Generando reglas adicionales (extremas y combinadas):")

        # ===================================================================
        # REGLAS CON TODAS LAS VARIABLES
        # ===================================================================

        # Regla: Todas Altas → Muy Alto
        all_high = {feat: 'Alto' for feat in feature_names}
        rule_high = FuzzyRule(all_high, (output_var_name, 'Muy_Alto'), weight=1.0)
        extreme_rules.append(rule_high)
        print(f"   {rule_high}")

        # Regla: Todas Bajas → Muy Bajo
        all_low = {feat: 'Bajo' for feat in feature_names}
        rule_low = FuzzyRule(all_low, (output_var_name, 'Muy_Bajo'), weight=1.0)
        extreme_rules.append(rule_low)
        print(f"   {rule_low}")

        # Regla: Todas Medias → Medio
        all_medium = {feat: 'Medio' for feat in feature_names}
        rule_medium = FuzzyRule(all_medium, (output_var_name, 'Medio'), weight=0.9)
        extreme_rules.append(rule_medium)
        print(f"   {rule_medium}")

        # ===================================================================
        # REGLAS CON COMBINACIONES PARCIALES (MÁS FLEXIBLES) - MEJORADAS
        # ===================================================================
        
        print(f"\n   → Reglas académicas (basadas en calificaciones):")

        # Si tenemos variables académicas (english, math, science), crear reglas específicas
        academic_vars = [v for v in feature_names if v in ['english', 'math', 'science']]

        if len(academic_vars) >= 2:
            # Regla: Notas altas → Rendimiento Alto
            academic_high = {feat: 'Alto' for feat in academic_vars}
            rule_academic_high = FuzzyRule(academic_high, (output_var_name, 'Alto'), weight=0.85)
            extreme_rules.append(rule_academic_high)
            print(f"     {rule_academic_high}")

            # Regla: Notas bajas → Rendimiento Bajo
            academic_low = {feat: 'Bajo' for feat in academic_vars}
            rule_academic_low = FuzzyRule(academic_low, (output_var_name, 'Bajo'), weight=0.85)
            extreme_rules.append(rule_academic_low)
            print(f"     {rule_academic_low}")

            # Regla: Notas medias → Rendimiento Medio
            academic_medium = {feat: 'Medio' for feat in academic_vars}
            rule_academic_medium = FuzzyRule(academic_medium, (output_var_name, 'Medio'), weight=0.80)
            extreme_rules.append(rule_academic_medium)
            print(f"     {rule_academic_medium}")
            
            # NUEVAS REGLAS: Combinaciones de 2 materias (más flexibles)
            if len(academic_vars) >= 3:
                # Regla: 2 de 3 materias altas → Rendimiento Alto
                for i in range(len(academic_vars)):
                    for j in range(i+1, len(academic_vars)):
                        two_vars_high = {academic_vars[i]: 'Alto', academic_vars[j]: 'Alto'}
                        rule_two_high = FuzzyRule(two_vars_high, (output_var_name, 'Alto'), weight=0.65)
                        extreme_rules.append(rule_two_high)
                        print(f"     {rule_two_high}")
                        
                        # Regla: 2 de 3 materias medias → Rendimiento Medio
                        two_vars_medium = {academic_vars[i]: 'Medio', academic_vars[j]: 'Medio'}
                        rule_two_medium = FuzzyRule(two_vars_medium, (output_var_name, 'Medio'), weight=0.60)
                        extreme_rules.append(rule_two_medium)
                        print(f"     {rule_two_medium}")

        print(f"\n   → Reglas de esfuerzo (studytime + attendance):")
        
        # Si tenemos studytime y attendance, crear reglas de esfuerzo
        if 'studytime' in feature_names and 'attendance' in feature_names:
            # Regla: Alto esfuerzo → Rendimiento Alto
            effort_high = {'studytime': 'Alto', 'attendance': 'Alto'}
            rule_effort_high = FuzzyRule(effort_high, (output_var_name, 'Alto'), weight=0.75)
            extreme_rules.append(rule_effort_high)
            print(f"     {rule_effort_high}")

            # Regla: Esfuerzo medio → Rendimiento Medio
            effort_medium = {'studytime': 'Medio', 'attendance': 'Medio'}
            rule_effort_medium = FuzzyRule(effort_medium, (output_var_name, 'Medio'), weight=0.70)
            extreme_rules.append(rule_effort_medium)
            print(f"     {rule_effort_medium}")

            # Regla: Bajo esfuerzo → Rendimiento Bajo
            effort_low = {'studytime': 'Bajo', 'attendance': 'Bajo'}
            rule_effort_low = FuzzyRule(effort_low, (output_var_name, 'Bajo'), weight=0.75)
            extreme_rules.append(rule_effort_low)
            print(f"     {rule_effort_low}")
            
            # NUEVAS REGLAS: Esfuerzo + Calificaciones
            if academic_vars:
                # Alto esfuerzo + notas medias → Rendimiento Medio-Alto
                effort_academic_1 = {'studytime': 'Alto', 'attendance': 'Alto', academic_vars[0]: 'Medio'}
                rule_ea1 = FuzzyRule(effort_academic_1, (output_var_name, 'Medio'), weight=0.65)
                extreme_rules.append(rule_ea1)
                print(f"     {rule_ea1}")
                
                # Esfuerzo medio + notas altas → Rendimiento Alto
                effort_academic_2 = {'studytime': 'Medio', academic_vars[0]: 'Alto'}
                rule_ea2 = FuzzyRule(effort_academic_2, (output_var_name, 'Alto'), weight=0.60)
                extreme_rules.append(rule_ea2)
                print(f"     {rule_ea2}")

        print(f"\n   → Reglas de variables individuales:")
        
        # Reglas con variables individuales importantes (solo las más críticas)
        for var in feature_names:
            if var in ['english', 'math', 'science']:
                # Variable individual alta → contribuye positivamente
                single_high = {var: 'Alto'}
                rule_single_high = FuzzyRule(single_high, (output_var_name, 'Medio'), weight=0.55)
                extreme_rules.append(rule_single_high)
                print(f"     {rule_single_high}")
                
                # Variable individual media → rendimiento medio
                single_medium = {var: 'Medio'}
                rule_single_medium = FuzzyRule(single_medium, (output_var_name, 'Medio'), weight=0.45)
                extreme_rules.append(rule_single_medium)
                print(f"     {rule_single_medium}")

        return extreme_rules

    def get_rules(self) -> List[FuzzyRule]:
        """Obtiene todas las reglas generadas."""
        return self.rules

    def get_rules_as_dicts(self) -> List[Dict]:
        """Obtiene reglas como lista de diccionarios."""
        return [rule.to_dict() for rule in self.rules]

    def print_rules_summary(self):
        """Imprime resumen de reglas generadas."""
        print(f"\n{'='*70}")
        print(f"RESUMEN DE REGLAS DIFUSAS")
        print(f"{'='*70}")

        for i, rule in enumerate(self.rules, 1):
            print(f"\nRegla {i}:")
            print(f"  {rule}")

        print(f"\n{'='*70}")


# ===============================================================================
# EJEMPLO DE USO
# ===============================================================================
if __name__ == "__main__":
    print("Este módulo debe usarse con un modelo FCM entrenado.")
    print("Ver app.py para ejemplo completo del pipeline.")
