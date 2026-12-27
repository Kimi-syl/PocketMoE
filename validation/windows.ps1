# Run from the repository root with the MSVC developer environment and g++ available.
param(
    [Parameter(Mandatory=$true)][string]$Llama,
    [Parameter(Mandatory=$true)][string]$First,
    [Parameter(Mandatory=$true)][string]$Packed,
    [Parameter(Mandatory=$true)][string]$Ple,
    [Parameter(Mandatory=$true)][string]$Output,
    [int]$Steps=4,
    [switch]$Native,
    [switch]$OracleOnly
)
$ErrorActionPreference="Stop"
function Assert-ExitCode {
    if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" }
}
$commit=git -C $Llama rev-parse HEAD
Assert-ExitCode
if ($commit -ne '9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe') { throw "Wrong llama.cpp revision" }
git -C $Llama diff --quiet HEAD --
Assert-ExitCode
$mode=if ($Native) { 'native' } else { 'portable' }
$root=Join-Path $Output $mode
$build=Join-Path $root 'build'
$extra=if ($Native) { @('-DGGML_NATIVE=ON') } else {
    @('-DGGML_NATIVE=OFF','-DGGML_CPU_REPACK=OFF','-DGGML_LLAMAFILE=OFF',
      '-DGGML_AVX=OFF','-DGGML_AVX2=OFF','-DGGML_AVX512=OFF','-DGGML_FMA=OFF',
      '-DGGML_SSE42=OFF','-DGGML_F16C=OFF')
}
cmake -G Ninja -S $Llama -B $build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DGGML_OPENMP=ON -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON @extra
Assert-ExitCode
cmake --build $build --target llama --parallel 10
Assert-ExitCode
$exe=Join-Path $build 'bin/oracle.exe'
g++ -std=c++17 -O2 "-I$Llama/include" "-I$Llama/ggml/include" validation/oracle.cpp "$build/src/llama.lib" "$build/ggml/src/ggml-base.lib" -o $exe
Assert-ExitCode
$env:PMOE_GGUF=(Resolve-Path $First).Path
$env:PMOE_PACKED=(Resolve-Path $Packed).Path
$env:PMOE_PLE=(Resolve-Path $Ple).Path
$env:PMOE_REFERENCE=(Resolve-Path $root).Path
$env:PMOE_ROWS=Join-Path $env:PMOE_REFERENCE 'rows'
$env:RAYON_NUM_THREADS='8'
& $exe $First $env:PMOE_ROWS
Assert-ExitCode
foreach($name in 'code','text','agent'){
    $caseArgs=@($First,"$root/validation-$name","validation/$name.txt","$Steps")
    if ($name -eq 'agent'){$caseArgs+='validation/turn2.txt'}
    & $exe @caseArgs
    Assert-ExitCode
}
if (!$OracleOnly) {
    cargo test --workspace --release
    Assert-ExitCode
    cargo test --workspace --release -- --ignored
    Assert-ExitCode
    cargo run --release -- validate $Packed $Ple $root $Steps
    Assert-ExitCode
}
