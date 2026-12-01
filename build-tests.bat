@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;%PATH%"
cmake -S . -B build -DBUILD_TESTING=ON > test-configure.log 2>&1
echo CONFIG-EXIT %ERRORLEVEL%
cmake --build build --target mmvq_multi_parity native_expert_parity bf16_gemv_parity -j 12 > test-build.log 2>&1
echo BUILD-EXIT %ERRORLEVEL%
