@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;%PATH%"
cd /d C:\Users\corov\Desktop\basalt-src
cmake --build build -j 12 > rebuild.log 2>&1
echo EXIT %ERRORLEVEL% >> rebuild.log
