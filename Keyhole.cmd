@echo off
rem For the user: double-click to open Keyhole, one window to start the engine, talk to the model and see the engine work (docs/app.md).
rem Keyhole.exe, the app's own window, where it has been built (docs/app.md); else the same app in an Edge window.
if exist "%~dp0app\native\target\release\Keyhole.exe" (start "" "%~dp0app\native\target\release\Keyhole.exe" & exit /b 0)
where node >nul 2>nul || (echo Keyhole needs Node.js: docs/setup.md, step 1. Git for Windows is needed only for the model's commands and Claude Code. & pause & exit /b 1)
node "%~dp0app\main.mjs" --app --detach
