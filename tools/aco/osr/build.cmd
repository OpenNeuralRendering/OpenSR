@echo off
rem Builds osr_aco_capture.exe (RADV capture front end for the kernels of runtime\aco\aco.txt). Needs VULKAN_SDK.
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath`) do set "VS=%%i"
call "%VS%\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul || exit /b 1
cd /d "%~dp0"
cl /nologo /std:c++17 /O2 /EHsc /MT /I"%VULKAN_SDK%\Include" osr_aco_capture.cpp /Fe:osr_aco_capture.exe || exit /b 1
