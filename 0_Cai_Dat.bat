@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==============================================================
echo   LYRICSYNC STUDIO — CAI DAT TU DONG (GPU CUDA / CPU)
echo ==============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [LOI] Khong tim thay Python! Hay cai Python 3.10+ truoc.
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/3] Dang tao moi truong ao (.venv)...
    python -m venv .venv
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip

echo.
echo [2/3] Dang nhan dien GPU NVIDIA...
where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
    echo  -> Phat hien GPU NVIDIA! Dang cai PyTorch ho tro CUDA 12.8...
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
) else (
    echo  -> Khong co GPU NVIDIA. Dang cai PyTorch ban CPU...
    pip install torch torchaudio
)

echo.
echo [3/3] Dang cai thu vien xu ly am thanh va Web UI...
pip install -r requirements.txt

echo.
echo ==============================================================
echo   HOAN TAT! Click dup "1_Chay_LyricSync.bat" de mo cong cu.
echo ==============================================================
pause
