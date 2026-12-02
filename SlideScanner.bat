@echo off
rem Launch SlideScanner GUI. You can drag a zip, folder or photos onto this file.
cd /d "%~dp0"
start "" pythonw -m slidescanner.gui %*
