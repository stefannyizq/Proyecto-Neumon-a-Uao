import sys
import os
import numpy as np 
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from detector_neumonia import preprocess

def test_preprocess_shape():
    dummy = np.zeros((512, 512, 3), dtype=np.uint8)
    result = preprocess(dummy)
    assert result.shape == (1, 512, 512, 1)

import numpy as np
import cv2
from image_utils import read_jpg_file

def test_read_jpg_file(tmp_path):
    # Crear imagen dummy
    dummy_img = np.zeros((512, 512, 3), dtype=np.uint8)

    # Guardarla temporalmente
    temp_file = tmp_path / "test.jpg"
    cv2.imwrite(str(temp_file), dummy_img)

    img_array, img_show = read_jpg_file(str(temp_file))

    assert img_array.shape == (512, 512, 3)
    assert img_array.dtype == np.uint8