@echo off
rem Build xqperft-gpu for the RTX 5070 (Blackwell, sm_120) on PhamPC.
rem CUDA comes from NVIDIA's pip wheels in C:\bsg\perft-bench\tools\cuda-venv (no admin install;
rem same toolchain as perft_gpu_2026, see perft-bench\build\build-perft-gpu-2026.cmd).
rem Host compiler: MSVC 14.44 (vcvars64). Set CUDA=<toolkit root> to use another toolkit,
rem ARCH=sm_xx for another GPU. Extra nvcc flags via XQFLAGS (e.g. -DBLOCK_SIZE=384).
rem Output: bin\xqperft_gpu.exe
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
if "%CUDA%"=="" set CUDA=C:\bsg\perft-bench\tools\cuda-venv\Lib\site-packages\nvidia\cu13
if "%ARCH%"=="" set ARCH=sm_120
if "%OUT%"=="" set OUT=%~dp0bin\xqperft_gpu.exe
rem LOG: compiler output (default bin\build.log; give each of several parallel builds its own)
if "%LOG%"=="" set LOG=%~dp0bin\build.log
cd /d "%~dp0"
if not exist bin mkdir bin
"%CUDA%\bin\nvcc.exe" -O3 -std=c++17 -arch=%ARCH% -I. -I"%CUDA%\include\cccl" -L"%CUDA%\lib\x64" -cudart static ^
  -Xcompiler "/O2 /EHsc /Zc:preprocessor" -Xptxas -v %XQFLAGS% ^
  perft_kernels.cu launcher.cpp main.cpp util.cpp tables.cpp zobrist.cpp ^
  -o "%OUT%" > "%LOG%" 2>&1
set RC=%ERRORLEVEL%
del /q "%OUT:.exe=.exp%" "%OUT:.exe=.lib%" 2>nul
if not "%RC%"=="0" (type "%LOG%" & exit /b 1)
echo built %OUT%
