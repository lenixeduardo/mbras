import sys
import os

# Garante que a raiz do projeto está no path do Python
# Necessário no Windows para o pytest encontrar sentiment_analyzer e main
sys.path.insert(0, os.path.dirname(__file__))
