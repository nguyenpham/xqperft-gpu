@echo off
rem Build the jieqi perft (jq.h, -DJIEQI) -> bin\jqperft_gpu.exe. Same toolchain as build.cmd.
rem The xiangqi build (build.cmd -> bin\xqperft_gpu.exe) is not affected.
setlocal
if "%OUT%"=="" set OUT=%~dp0bin\jqperft_gpu.exe
set XQFLAGS=-DJIEQI %XQFLAGS%
call "%~dp0build.cmd"
