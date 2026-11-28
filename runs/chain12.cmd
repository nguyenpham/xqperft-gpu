@echo off
rem Start position perft 12, started when the perft 11 run (PID given as %1) has exited.
rem Root moves are checkpointed to runs\start12.progress: to resume after a stop, run the
rem last line again (finished root moves are read back, not searched again).
cd /d C:\bsg\xqperft-gpu
:wait
tasklist /FI "PID eq %1" 2>nul | find "%1" >nul
if not errorlevel 1 (
  ping -n 61 127.0.0.1 >nul
  goto wait
)
copy /y bin\xqperft_gpu_new.exe bin\xqperft_gpu.exe >nul
echo started %date% %time% >> runs\start12.log
bin\xqperft_gpu.exe startpos 12 -from 12 -ld 7 -htt 10000 -progress runs\start12.progress >> runs\start12.log 2>> runs\start12.err
