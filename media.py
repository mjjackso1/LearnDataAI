# Owner: Jamie Sterling
# TODO: audio input/output and explanations of uploaded or course images.
# No video generation.

from __future__ import annotations
import base64
import hashlib
import io
import json
import math
import os
import re
from functools import partial
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
from coaching_agent import coach, effective_mode
from review_agent import (MAX_IMAGE_SIDE, SUPPORTED_EXTENSIONS, analyze_evidence,
                          check_image_quality, get_model_name, get_openai_api_key, load_pages)


