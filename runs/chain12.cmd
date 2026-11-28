@echo off
rem Start position perft 12. With a PID argument it first waits until that process
rem (the perft 11 run) has exited. Root moves are checkpointed to runs\start12.progress:
rem to resume after a stop or reboot just run this file again without argument
rem (finished root moves are read back, not searched again).
cd /d C:\bsg\xqperft-gpu
if "%1"=="" goto run
:wait
%SystemRoot%\System32\tasklist.exe /FI "PID eq %1" 2>nul | %SystemRoot%\System32\find.exe " %1 " >nul
if not errorlevel 1 (
  %SystemRoot%\System32\ping.exe -n 61 127.0.0.1 >nul
  goto wait
)
:run
if exist bin\xqperft_gpu_new.exe move /y bin\xqperft_gpu_new.exe bin\xqperft_gpu.exe >nul
echo started %date% %time% >> runs\start12.log
bin\xqperft_gpu.exe startpos 12 -from 12 -ld 7 -htt 10000 -progress runs\start12.progress >> runs\start12.log 2>> runs\start12.err
echo ended %date% %time% >> runs\start12.log
