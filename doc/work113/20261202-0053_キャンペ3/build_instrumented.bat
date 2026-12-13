@echo off
REM Configure and build the instrumented campaign-3 tree.
REM
REM The compiler is pinned to cl, exactly as CI does
REM (.github/workflows/isr-verification.yml: -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl).
REM Leaving it to oneAPI's setvars picks icx, which is NOT the shipping compiler.
REM
REM Usage: build_instrumented.bat <tree> <build dir>

setlocal EnableExtensions

set "TREE=%~1"
set "BUILD=%~2"
if "%TREE%"=="" exit /b 2
if "%BUILD%"=="" exit /b 2

call "C:\Program Files\Microsoft Visual Studio\18\Enterprise\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 exit /b 3
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
if errorlevel 1 exit /b 4

cmake -S "%TREE%" -B "%BUILD%" -G "Ninja Multi-Config" ^
      -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl ^
      -DCONVOPEQ_REQUIRE_MKL=ON
if errorlevel 1 exit /b 5

cmake --build "%BUILD%" --config Release --target ConvoPeq
if errorlevel 1 exit /b 6

echo BUILD_OK
