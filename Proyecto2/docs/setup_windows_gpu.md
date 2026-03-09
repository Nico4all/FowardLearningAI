\
# Setup (Windows + venv + GPU con PyTorch)

Ruta del proyecto (según tu consigna): `C:\Users\Nico4all\Documents\redes\Proyecto2`

## 1) Crear carpeta
En PowerShell:
```powershell
mkdir C:\Users\Nico4all\Documents\redes\Proyecto2
cd C:\Users\Nico4all\Documents\redes\Proyecto2
```

## 2) Crear y activar venv
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
```

## 3) Instalar dependencias
```powershell
pip install -r requirements.txt
```

## 4) Verificar GPU
En Python:
```python
import torch
print(torch.__version__)
print("CUDA disponible:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
```

Si `torch.cuda.is_available()` da `False`, suele ser por:
- driver desactualizado
- instalaste PyTorch CPU-only
- CUDA/cuDNN incompatibles

> Nota: como regla práctica, descarga PyTorch desde el comando oficial del sitio de PyTorch (selector de instalación) para asegurar la build correcta de CUDA.
