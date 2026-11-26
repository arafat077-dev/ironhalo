@echo off
rem Double-click this file: it opens a terminal in the project folder with the
rem ironhalo Python environment already active. Then type e.g.  python demo.py
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" ironhalo
echo.
echo IronHalo ready. Try:  python demo.py
echo.
cmd /k
