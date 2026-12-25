$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $PSScriptRoot 'cache'
$python = Join-Path $cache 'python-3.12.10-amd64.exe'
$output = Join-Path $project 'dist'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$zip = Join-Path $cache 'app-payload.zip'
$exe = Join-Path $output 'RTSP-Plate-Checker-Setup-x64.exe'
New-Item -ItemType Directory -Force -Path $cache, $output | Out-Null
if (-not (Test-Path -LiteralPath $python)) {
    Invoke-WebRequest -UseBasicParsing 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile $python
}
$signature = Get-AuthenticodeSignature -LiteralPath $python
if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
    throw 'The embedded Python installer signature could not be verified.'
}
$files = @('app.py', 'dashboard.py', 'playback.py', 'telegram_notify.py', 'appearance.py', 'plate_format.py', 'yolo11n.onnx', 'helmet-rider.onnx',
    'requirements.txt', 'start.cmd', 'start-debug.cmd', 'THIRD_PARTY_NOTICES.md')
$upstream = 'third_party/vietnam-license-plate-recognition'
$files += @('recognition.py', 'LICENSE', 'README.md', 'models/README.md',
    'models/plate_detector.pt', 'models/plate_ocr_vn.onnx', 'models/plate_ocr_vn_config.yaml',
    'models/ocr_vn_provenance.json') | ForEach-Object { "$upstream/$_" }
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$stream = [System.IO.File]::Create($zip)
try {
    $archive = [System.IO.Compression.ZipArchive]::new($stream, 'Create', $true)
    try {
        foreach ($file in $files) {
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $archive, (Join-Path $project $file), "app/$file", 'Optimal') | Out-Null
        }
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $archive, $python, 'python-3.12.10-amd64.exe', 'NoCompression') | Out-Null
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $archive, (Join-Path $PSScriptRoot 'HUONG-DAN-CAI-DAT.txt'), 'app/HUONG-DAN-CAI-DAT.txt', 'Optimal') | Out-Null
    } finally { $archive.Dispose() }
} finally { $stream.Dispose() }
$compileArgs = @('/nologo', '/codepage:65001', '/platform:x64', '/target:exe',
    "/out:$exe", "/resource:$zip,AppPayload", '/reference:System.Windows.Forms.dll',
    '/reference:System.IO.Compression.dll', '/reference:System.IO.Compression.FileSystem.dll',
    (Join-Path $PSScriptRoot 'Setup.cs'))
& $compiler @compileArgs
if ($LASTEXITCODE -ne 0) { throw 'Failed to compile setup executable.' }
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'HUONG-DAN-CAI-DAT.txt') -Destination $output -Force
Get-Item -LiteralPath $exe | Select-Object FullName, Length
