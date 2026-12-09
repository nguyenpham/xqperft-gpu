@echo off
rem Build the jieqi perft (jq.h, -DJIEQI) -> bin\jqperft_gpu.exe. Same toolchain as build.cmd.
rem The xiangqi build (build.cmd -> bin\xqperft_gpu.exe) is not affected.
setlocal
if "%OUT%"=="" set OUT=%~dp0bin\jqperft_gpu.exe
rem MIN_BLOCKS_PER_MP=3: 168 registers for the jieqi leaf, fastest on the RTX 5070 (perft 6, 2026-12-09:
rem 3 -> 112.4 s, 4 -> 115.5 s, 2 -> 146.9 s; the xiangqi default 4 gives 128 registers + spills).
set XQFLAGS=-DJIEQI -DMIN_BLOCKS_PER_MP=3 %XQFLAGS%
call "%~dp0build.cmd"
