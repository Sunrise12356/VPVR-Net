param(
    [string]$PythonExe = "",
    [string]$ThirdPartyDir = "third_party"
)

$ErrorActionPreference = "Stop"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
if ($PythonExe -eq "" -and $env:CONDA_PREFIX -and (Test-Path "$env:CONDA_PREFIX\python.exe")) {
    $PythonExe = "$env:CONDA_PREFIX\python.exe"
}
if ($PythonExe -eq "") { $PythonExe = "python" }

$pythonVersion = & $PythonExe -c "import sys; print('.'.join(map(str, sys.version_info[:3])))"
if ($LASTEXITCODE -ne 0) { throw "Unable to query Python version." }
Write-Host "Using Python: $PythonExe ($pythonVersion)"

# Official nnU-Net v2 architecture dependency. The main project uses only the
# PlainConvUNet architecture so all methods can share the same partial-label
# data, loss, optimizer, and evaluation protocol.
& $PythonExe -m pip install "dynamic-network-architectures==0.4.4"
if ($LASTEXITCODE -ne 0) { throw "Failed to install dynamic-network-architectures 0.4.4." }

$mednextCommit = "0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba"
$mednextDir = Join-Path $ThirdPartyDir "MedNeXt"
if (-not (Test-Path $mednextDir)) {
    New-Item -ItemType Directory -Force -Path $ThirdPartyDir | Out-Null
    git clone https://github.com/MIC-DKFZ/MedNeXt.git $mednextDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone the official MedNeXt repository." }
}
git -C $mednextDir fetch --depth 1 origin $mednextCommit
if ($LASTEXITCODE -ne 0) { throw "Failed to fetch the pinned MedNeXt commit." }
git -C $mednextDir checkout --detach $mednextCommit
if ($LASTEXITCODE -ne 0) { throw "Failed to checkout the pinned MedNeXt commit." }
& $PythonExe -m pip install --no-deps -e $mednextDir
if ($LASTEXITCODE -ne 0) { throw "Failed to install the MedNeXt architecture package." }

$manifest = [ordered]@{
    protocol = "external_model_dependencies_v1"
    nnunet_architecture_package = "dynamic-network-architectures"
    nnunet_architecture_version = "0.4.4"
    mednext_repository = "https://github.com/MIC-DKFZ/MedNeXt.git"
    mednext_commit = $mednextCommit
}
$manifestPath = Join-Path $ThirdPartyDir "comparison_model_sources.json"
$manifest | ConvertTo-Json | Set-Content -Path $manifestPath -Encoding UTF8

& $PythonExe -c "from dynamic_network_architectures.architectures.unet import PlainConvUNet; from nnunet_mednext import create_mednext_v1; print('External comparison model imports passed.')"
if ($LASTEXITCODE -ne 0) { throw "External comparison model import check failed." }
Write-Host "Pinned dependency manifest: $manifestPath"
