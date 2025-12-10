"""
Script de diagnóstico para verificar la instalación y ejecución.
"""

import sys
import subprocess
import os

print("=" * 60)
print("DIAGNÓSTICO DEL SISTEMA")
print("=" * 60)

# 1. Verificar Python
print("\n1. Verificando Python...")
print(f"   Versión de Python: {sys.version}")
print(f"   Ejecutable: {sys.executable}")

# 2. Verificar módulos
print("\n2. Verificando módulos instalados...")
modulos = ['streamlit', 'pandas', 'numpy', 'matplotlib', 'plotly', 'sklearn']
for mod in modulos:
    try:
        if mod == 'sklearn':
            import sklearn
            print(f"   ✅ {mod} - OK")
        else:
            m = __import__(mod)
            if hasattr(m, '__version__'):
                print(f"   ✅ {mod} - OK (v{m.__version__})")
            else:
                print(f"   ✅ {mod} - OK")
    except ImportError as e:
        print(f"   ❌ {mod} - ERROR: {e}")

# 3. Verificar archivo app.py
print("\n3. Verificando archivos...")
if os.path.exists('app.py'):
    print("   ✅ app.py existe")
    size = os.path.getsize('app.py')
    print(f"   Tamaño: {size} bytes")
else:
    print("   ❌ app.py NO existe")

if os.path.exists('bd_students_per_v2.csv'):
    print("   ✅ bd_students_per_v2.csv existe")
else:
    print("   ❌ bd_students_per_v2.csv NO existe")

# 4. Intentar importar módulos del proyecto
print("\n4. Verificando módulos del proyecto...")
modulos_proyecto = ['membership_functions', 'fuzzy_system', 'fcm_clustering']
for mod in modulos_proyecto:
    try:
        __import__(mod)
        print(f"   ✅ {mod}.py - OK")
    except ImportError as e:
        print(f"   ❌ {mod}.py - ERROR: {e}")

# 5. Intentar ejecutar streamlit
print("\n5. Intentando ejecutar streamlit...")
try:
    result = subprocess.run(
        [sys.executable, '-m', 'streamlit', '--version'],
        capture_output=True,
        text=True,
        timeout=10
    )
    if result.returncode == 0:
        print(f"   ✅ Streamlit funciona: {result.stdout.strip()}")
    else:
        print(f"   ❌ Error: {result.stderr}")
except Exception as e:
    print(f"   ❌ Error al ejecutar streamlit: {e}")

print("\n" + "=" * 60)
print("FIN DEL DIAGNÓSTICO")
print("=" * 60)

