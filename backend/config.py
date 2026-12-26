# -*- coding: utf-8 -*-
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

class Config:
    MODEL_PATH = PROJECT_ROOT / "weights" / "pcb_best.pt"
    BACKEND_DIR = PROJECT_ROOT / "backend"
    UPLOAD_DIR = BACKEND_DIR / "uploads"
    RESULT_DIR = BACKEND_DIR / "results"
    DATABASE_PATH = BACKEND_DIR / "database" / "pcb_vision.db"
    MAX_CONTENT_LENGTH = 20 * 1024 * 1024
    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    CLASS_NAMES = {
        0: "insufficient_solder", 1: "excess_solder", 2: "solder_bridge",
        3: "solder_void", 4: "missing_component", 5: "shifted_component",
        6: "burn", 7: "physical_damage", 8: "oxidation"
    }