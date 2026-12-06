import os
import sys

# Import the app's modules (app.py's folder) without installing anything.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
