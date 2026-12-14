@echo off
REM VoltQueue - Windows exe derleme
pip install -r requirements.txt pyinstaller
cd src
pyinstaller --noconfirm --clean --onefile --windowed --name VoltQueue ^
  --icon ..\assets\icon.ico --version-file ..\version_info.txt ^
  --add-data "viewer.html;." --add-data "..\assets\icon.ico;." ^
  --hidden-import osqp.ext_builtin --hidden-import osqp.builtin --hidden-import datatab ^
  --exclude-module tkinter main.py
cd ..
echo Cikti: src\dist\VoltQueue.exe
