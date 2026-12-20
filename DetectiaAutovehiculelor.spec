# DetectiaAutovehiculelor.spec
# Reteta PyInstaller pentru executabilul interfetei grafice (gui.py). Din folderul proiectului, cu mediul .venv:
#     python -m pip install pyinstaller
#     python -m PyInstaller DetectiaAutovehiculelor.spec --noconfirm
# Rezultatul: dist\DetectiaAutovehiculelor\DetectiaAutovehiculelor.exe, langa el folderul _internal (Python, bibliotecile,
# modelele). Folderul dist\DetectiaAutovehiculelor se copiaza intreg; programul nu are nevoie de Python sau de internet.
# Marimea (~3,3 GB) vine aproape toata din PyTorch cu CUDA; fara placa video NVIDIA, YOLO ruleaza pe procesor (mai incet).
# Executabilul se reface dupa orice modificare a codului.
import sys

from PyInstaller.utils.hooks import collect_dynamic_libs

sys.path.insert(0, SPECPATH)
from ultralytics.utils.downloads import attempt_download_asset  # noqa: E402
from model_loader import MODEL_PATH  # noqa: E402
from plate_reader import DETECTOR_MODEL, MODELS_DIR, OCR_MODEL, model_files  # noqa: E402

# modelele intra in executabil; daca lipsesc din proiect, se descarca acum
attempt_download_asset(MODEL_PATH)
model_files()

a = Analysis(
    ["gui.py"],
    pathex=[SPECPATH],
    # torchvision 0.29 isi incarca operatiile compilate (NMS etc.: _C_stable.pyd, image_stable.pyd) dupa cale, nu prin
    # import, iar carligul PyInstaller stie doar numele vechi (_C, image). Fara ele, chiar importul torchvision esueaza
    # („operator torchvision::nms does not exist”) si procesarea se opreste, desi YOLO26 nu foloseste NMS.
    binaries=collect_dynamic_libs("torchvision", search_patterns=["*.dll", "*.pyd"]),
    datas=[
        (MODEL_PATH, "."),
        (str(MODELS_DIR / DETECTOR_MODEL), f"modele_lpr/{DETECTOR_MODEL}"),
        (str(MODELS_DIR / OCR_MODEL), f"modele_lpr/{OCR_MODEL}"),
        ("icon.ico", "."),
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DetectiaAutovehiculelor",
    icon="icon.ico",
    console=False,          # fara fereastra de consola; mesajele ajung in jurnal.txt (vezi gui.py)
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="DetectiaAutovehiculelor", upx=False)
