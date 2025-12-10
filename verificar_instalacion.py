"""
Script para verificar que todas las dependencias estén instaladas.
"""

import sys

dependencias = [
    'streamlit',
    'pandas',
    'numpy',
    'matplotlib',
    'plotly',
    'sklearn'
]

print("🔍 Verificando dependencias...\n")

todas_ok = True
for dep in dependencias:
    try:
        if dep == 'sklearn':
            __import__('sklearn')
            print(f"✅ {dep} - OK")
        else:
            __import__(dep)
            print(f"✅ {dep} - OK")
    except ImportError:
        print(f"❌ {dep} - NO INSTALADO")
        todas_ok = False

print("\n" + "="*50)
if todas_ok:
    print("✅ Todas las dependencias están instaladas correctamente!")
    print("\nPara ejecutar la aplicación, usa:")
    print("   python -m streamlit run app.py")
else:
    print("❌ Faltan algunas dependencias.")
    print("\nInstala las dependencias con:")
    print("   pip install -r requirements.txt")
    print("   o")
    print("   python -m pip install streamlit pandas numpy matplotlib plotly scikit-learn")

