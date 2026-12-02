@echo off
rem Запуск Slides. Можно перетащить на этот файл zip, папку или фото.
start "" pythonw "%~dp0slides_gui.py" %*
