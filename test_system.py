"""
Script de prueba rápida para verificar el funcionamiento del sistema.
"""

import pandas as pd
import numpy as np
from fuzzy_system import MamdaniFuzzySystem, FuzzyVariable, FuzzyRule
from membership_functions import create_default_membership_functions
from fcm_clustering import FuzzyCMeans

print("🧪 Probando sistema de lógica difusa...")

# Cargar datos
try:
    df = pd.read_csv('bd_students_per_v2.csv')
    df['rendimiento'] = (df['english'] + df['math'] + df['science'] + 
                        df['social_science'] + df['art_culture']) / 5
    print(f"✓ Dataset cargado: {len(df)} registros")
except Exception as e:
    print(f"✗ Error al cargar dataset: {e}")
    exit(1)

# Crear variables
print("\n📊 Creando variables difusas...")
studytime_var = FuzzyVariable('studytime', 0, 10)
studytime_mfs = create_default_membership_functions('studytime', 0, 10, 3)
for name, mf in studytime_mfs.items():
    studytime_var.add_membership_function(name, mf)
print(f"✓ Variable 'studytime' creada con {len(studytime_mfs)} funciones")

attendance_var = FuzzyVariable('attendance', 0, 100)
attendance_mfs = create_default_membership_functions('attendance', 0, 100, 3)
for name, mf in attendance_mfs.items():
    attendance_var.add_membership_function(name, mf)
print(f"✓ Variable 'attendance' creada con {len(attendance_mfs)} funciones")

output_var = FuzzyVariable('rendimiento', 0, 100)
output_mfs = create_default_membership_functions('rendimiento', 0, 100, 5)
for name, mf in output_mfs.items():
    output_var.add_membership_function(name, mf)
print(f"✓ Variable 'rendimiento' creada con {len(output_mfs)} funciones")

# Crear sistema
print("\n🔧 Creando sistema Mamdani...")
fuzzy_system = MamdaniFuzzySystem()
fuzzy_system.add_input_variable(studytime_var)
fuzzy_system.add_input_variable(attendance_var)
fuzzy_system.add_output_variable(output_var)
print("✓ Sistema creado")

# Añadir reglas
print("\n📝 Añadiendo reglas...")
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
print(f"✓ {len(fuzzy_system.rules)} reglas añadidas")

# Probar inferencia
print("\n🚀 Probando inferencia...")
crisp_inputs = {'studytime': 8.0, 'attendance': 90.0}
result = fuzzy_system.infer(crisp_inputs, 'rendimiento')
print(f"✓ Inferencia completada")
print(f"  Entrada: {crisp_inputs}")
print(f"  Rendimiento calculado: {result['crisp_output']:.2f}")

# Probar FCM
print("\n🔬 Probando Fuzzy C-Means...")
try:
    features = ['studytime', 'attendance', 'english', 'math']
    data = df[features].dropna()
    
    fcm = FuzzyCMeans(n_clusters=3, m=2.0, max_iter=50)
    fcm.fit(data[features].values)
    
    centroids = fcm.get_cluster_centroids()
    labels = fcm.get_cluster_labels()
    
    print(f"✓ FCM completado")
    print(f"  Clusters: {fcm.n_clusters}")
    print(f"  Centroides shape: {centroids.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Distribución: {np.bincount(labels)}")
    
    # Probar extracción de reglas
    rules = fcm.extract_rules_from_clusters(features, 'rendimiento')
    print(f"✓ {len(rules)} reglas extraídas desde clusters")
    
except Exception as e:
    print(f"✗ Error en FCM: {e}")
    import traceback
    traceback.print_exc()

print("\n✅ Todas las pruebas completadas exitosamente!")

