"""
===============================================================================
MÓDULO: MAMDANI FUZZY INFERENCE SYSTEM
===============================================================================
Propósito: Motor de inferencia difusa tipo Mamdani para predicción de rendimiento.

Rol en el pipeline:
    [CSV] → [Data Loader] → [FCM] → [Membership] → [Rules] → [MAMDANI]
                                                               ^^^^^^^^
                                                               ESTAMOS AQUÍ

Decisiones de IA en este módulo:
    1. Fuzzificación: Convertir valores crisp a grados de pertenencia
    2. Evaluación de reglas: Calcular grado de activación (operador MIN)
    3. Implicación: Recortar funciones de consecuentes
    4. Agregación: Combinar todas las salidas (operador MAX)
    5. Desfuzzificación: Convertir salida difusa a valor crisp (centroide)

Este es el MOTOR DE RAZONAMIENTO del sistema. Usa el conocimiento
extraído por FCM (reglas y funciones de pertenencia) para hacer predicciones.

Flujo de inferencia Mamdani:
    Entrada crisp → Fuzzificación → Evaluación de reglas → Agregación
    → Desfuzzificación → Salida crisp

===============================================================================
"""

import numpy as np
from typing import Dict, List, Tuple
from rule_generator import FuzzyRule
from membership import FuzzyVariable


class MamdaniFuzzySystem:
    """
    Sistema de inferencia difusa tipo Mamdani.

    Este sistema implementa el razonamiento difuso clásico de Mamdani,
    usando funciones de pertenencia y reglas generadas automáticamente
    desde el análisis FCM de datos reales.
    """

    def __init__(self):
        """Inicializa el sistema de inferencia."""
        self.input_variables = {}   # Variables de entrada
        self.output_variables = {}  # Variables de salida
        self.rules = []            # Reglas IF-THEN
        self.last_inference_details = {}  # Detalles de última inferencia

    def add_input_variable(self, variable: FuzzyVariable):
        """
        Añade una variable de entrada al sistema.

        Args:
            variable: Variable difusa de entrada
        """
        self.input_variables[variable.name] = variable

    def add_output_variable(self, variable: FuzzyVariable):
        """
        Añade una variable de salida al sistema.

        Args:
            variable: Variable difusa de salida
        """
        self.output_variables[variable.name] = variable

    def add_rule(self, rule: FuzzyRule):
        """
        Añade una regla al sistema.

        Args:
            rule: Regla difusa IF-THEN
        """
        self.rules.append(rule)

    def add_rules(self, rules: List[FuzzyRule]):
        """
        Añade múltiples reglas al sistema.

        Args:
            rules: Lista de reglas difusas
        """
        self.rules.extend(rules)

    def infer(self, crisp_inputs: Dict[str, float],
             output_var_name: str) -> Dict:
        """
        Realiza inferencia difusa completa.

        ALGORITMO MAMDANI:
        1. FUZZIFICACIÓN: Convertir entradas crisp a grados de pertenencia
        2. EVALUACIÓN: Para cada regla:
           a) Evaluar antecedentes (operador MIN para AND)
           b) Calcular grado de activación de la regla
        3. IMPLICACIÓN: Recortar funciones de consecuentes según activación
        4. AGREGACIÓN: Combinar todas las salidas (operador MAX)
        5. DESFUZZIFICACIÓN: Método del centroide para obtener valor crisp

        Args:
            crisp_inputs: Diccionario {variable: valor}
                         Ej: {'studytime': 7.5, 'attendance': 85, ...}
            output_var_name: Nombre de la variable de salida

        Returns:
            Diccionario con:
                - 'crisp_output': Valor desfuzzificado final
                - 'fuzzy_output': Array con salida difusa agregada
                - 'x_range': Rango de valores de salida
                - 'activated_rules': Reglas que se activaron
                - 'fuzzified_inputs': Valores de entrada fuzzificados
        """
        print(f"\n{'='*70}")
        print(f"INICIANDO INFERENCIA DIFUSA MAMDANI")
        print(f"{'='*70}")

        # =================================================================
        # PASO 1: FUZZIFICACIÓN
        # =================================================================
        print(f"\n[1/5] FUZZIFICACIÓN DE ENTRADAS")
        print("-" * 70)

        fuzzified_inputs = {}
        for var_name, value in crisp_inputs.items():
            if var_name in self.input_variables:
                fuzzified = self.input_variables[var_name].fuzzify(value)
                fuzzified_inputs[var_name] = fuzzified

                print(f"\n{var_name} = {value:.2f}")
                for fuzzy_set, degree in fuzzified.items():
                    if degree > 0.01:
                        print(f"  → {fuzzy_set}: μ = {degree:.3f}")

        # =================================================================
        # PASO 2 & 3: EVALUACIÓN DE REGLAS E IMPLICACIÓN
        # =================================================================
        print(f"\n[2/5] EVALUACIÓN DE REGLAS")
        print("-" * 70)

        output_var = self.output_variables[output_var_name]
        aggregated_output = np.zeros(1000)  # Discretización
        x_range = np.linspace(output_var.min_val, output_var.max_val, 1000)

        activated_rules = []

        for rule_idx, rule in enumerate(self.rules):
            if rule.consequent[0] != output_var_name:
                continue

            # Evaluar antecedentes (operador MIN para AND)
            activation = self._evaluate_rule_antecedents(rule, fuzzified_inputs)

            # Umbral ajustable: 0.01 es un buen balance
            # - Muy bajo (0.001): Activa demasiadas reglas débiles
            # - Muy alto (0.5): Puede no activar ninguna regla
            # - Óptimo (0.01): Activa reglas relevantes sin ser demasiado restrictivo
            if activation > 0.01:  # Umbral ajustado para activaciones significativas
                activated_rules.append({
                    'rule': rule,
                    'activation': activation,
                    'index': rule_idx
                })

                print(f"\n✓ Regla {rule_idx + 1} activada (α = {activation:.3f}):")
                print(f"  {rule}")

                # Implicación: Recortar función de consecuente
                consequent_set = rule.consequent[1]
                if consequent_set in output_var.membership_functions:
                    mf = output_var.membership_functions[consequent_set]
                    membership_values = mf.evaluate(x_range)

                    # Aplicar operador MIN (implicación de Mamdani)
                    clipped = np.minimum(membership_values, activation)

                    # Agregación: Operador MAX
                    aggregated_output = np.maximum(aggregated_output, clipped)

        print(f"\nReglas activadas: {len(activated_rules)} de {len(self.rules)}")

        # =================================================================
        # CASO ESPECIAL: NINGUNA REGLA ACTIVADA
        # =================================================================
        if len(activated_rules) == 0:
            print("\n⚠️ ADVERTENCIA: Ninguna regla fue activada (umbral de activación no alcanzado)")
            print("→ Usando VALOR POR DEFECTO (punto medio del rango)")

            # Calcular valor medio del rango de salida
            default_output = (output_var.min_val + output_var.max_val) / 2

            print(f"→ Rango de salida: [{output_var.min_val:.2f}, {output_var.max_val:.2f}]")
            print(f"→ Valor por defecto: {default_output:.2f}")

            classification = self._classify_output(default_output)

            print(f"\n{'='*70}")
            print(f"INFERENCIA COMPLETADA (Modo por defecto)")
            print(f"{'='*70}\n")

            # Guardar detalles
            self.last_inference_details = {
                'crisp_output': default_output,
                'fuzzy_output': np.zeros_like(aggregated_output),
                'x_range': x_range,
                'activated_rules': [],
                'fuzzified_inputs': fuzzified_inputs,
                'classification': classification,
                'default_mode': True  # Flag para indicar que se usó valor por defecto
            }

            return self.last_inference_details

        # =================================================================
        # PASO 4: AGREGACIÓN
        # =================================================================
        print(f"\n[3/5] AGREGACIÓN (Operador MAX)")
        print("-" * 70)
        print(f"Salida difusa agregada calculada")

        # =================================================================
        # PASO 5: DESFUZZIFICACIÓN
        # =================================================================
        print(f"\n[4/5] DESFUZZIFICACIÓN (Método del Centroide)")
        print("-" * 70)

        crisp_output = self._defuzzify_centroid(x_range, aggregated_output)

        print(f"Valor crisp calculado: {crisp_output:.2f}")

        # =================================================================
        # CLASIFICACIÓN FINAL
        # =================================================================
        print(f"\n[5/5] CLASIFICACIÓN FINAL")
        print("-" * 70)

        classification = self._classify_output(crisp_output)
        print(f"Rendimiento: {crisp_output:.2f} → {classification}")

        print(f"\n{'='*70}")
        print(f"INFERENCIA COMPLETADA")
        print(f"{'='*70}\n")

        # Guardar detalles para visualización
        self.last_inference_details = {
            'crisp_output': crisp_output,
            'fuzzy_output': aggregated_output,
            'x_range': x_range,
            'activated_rules': activated_rules,
            'fuzzified_inputs': fuzzified_inputs,
            'classification': classification
        }

        return self.last_inference_details

    def _evaluate_rule_antecedents(self, rule: FuzzyRule,
                                   fuzzified_inputs: Dict[str, Dict[str, float]]) -> float:
        """
        Evalúa los antecedentes de una regla.

        OPERADOR AND: Usa MIN (norma t-norm)
        α = MIN(μ_A1(x1), μ_A2(x2), ..., μ_An(xn))

        Args:
            rule: Regla a evaluar
            fuzzified_inputs: Entradas fuzzificadas

        Returns:
            Grado de activación de la regla (0-1)
        """
        activation_degrees = []

        for var_name, fuzzy_set in rule.antecedents.items():
            if var_name in fuzzified_inputs:
                degree = fuzzified_inputs[var_name].get(fuzzy_set, 0.0)
                activation_degrees.append(degree)

        if not activation_degrees:
            return 0.0

        # Operador MIN para AND, multiplicado por peso de la regla
        return min(activation_degrees) * rule.weight

    def _defuzzify_centroid(self, x_range: np.ndarray,
                           membership_values: np.ndarray) -> float:
        """
        Desfuzzificación por método del centroide.

        FÓRMULA:
        y* = Σ(y_i * μ(y_i)) / Σμ(y_i)

        Donde:
        - y_i: valores del dominio
        - μ(y_i): grados de pertenencia agregados

        Args:
            x_range: Valores del dominio de salida
            membership_values: Grados de pertenencia agregados

        Returns:
            Valor crisp desfuzzificado
        """
        # Evitar división por cero
        if np.sum(membership_values) == 0:
            # Si no hay salida difusa, retornar punto medio
            return (x_range[0] + x_range[-1]) / 2

        numerator = np.sum(x_range * membership_values)
        denominator = np.sum(membership_values)

        return numerator / denominator if denominator > 0 else (x_range[0] + x_range[-1]) / 2

    def _classify_output(self, value: float) -> str:
        """
        Clasifica el valor de salida en categorías interpretables.

        Args:
            value: Valor de rendimiento

        Returns:
            Clasificación textual
        """
        if value >= 80:
            return "Excelente 🟢"
        elif value >= 60:
            return "Bueno 🟡"
        elif value >= 40:
            return "Regular 🟠"
        else:
            return "Bajo 🔴"

    def get_last_inference_details(self) -> Dict:
        """
        Obtiene detalles de la última inferencia realizada.

        Útil para visualización y debugging.

        Returns:
            Diccionario con detalles de inferencia
        """
        return self.last_inference_details

    def get_rules_summary(self) -> List[str]:
        """
        Obtiene resumen textual de todas las reglas.

        Returns:
            Lista de strings con reglas
        """
        return [str(rule) for rule in self.rules]

    def print_system_summary(self):
        """Imprime resumen del sistema configurado."""
        print(f"\n{'='*70}")
        print(f"RESUMEN DEL SISTEMA DIFUSO MAMDANI")
        print(f"{'='*70}")

        print(f"\nVariables de entrada: {len(self.input_variables)}")
        for var_name, var in self.input_variables.items():
            n_mfs = len(var.membership_functions)
            print(f"  • {var_name}: {n_mfs} conjuntos difusos")

        print(f"\nVariables de salida: {len(self.output_variables)}")
        for var_name, var in self.output_variables.items():
            n_mfs = len(var.membership_functions)
            print(f"  • {var_name}: {n_mfs} conjuntos difusos")

        print(f"\nReglas totales: {len(self.rules)}")

        print(f"\n{'='*70}\n")


# ===============================================================================
# EJEMPLO DE USO
# ===============================================================================
if __name__ == "__main__":
    print("Este módulo debe usarse como parte del pipeline completo.")
    print("Ver app.py para ejemplo completo.")
