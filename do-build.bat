@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;%PATH%"
cd /d C:\Users\corov\Desktop\basalt-src
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120 > cmake-configure.log 2>&1
echo CONFIGURE-EXIT %ERRORLEVEL%
cmake --build build -j 12 > build-run.log 2>&1
echo BUILD-EXIT %ERRORLEVEL%
