# Run on the Windows PC in PowerShell as Administrator, from the folder holding neurosig-5070.pub:
#   powershell -ExecutionPolicy Bypass -File .\authorize_key.ps1
# Installs the Mac's PUBLIC key for SSH (both locations Windows may use), fixes permissions, restarts sshd, prints checks.
$ErrorActionPreference = "Stop"
$k = (Get-Content -Raw "$PSScriptRoot\neurosig-5070.pub").Trim()
if ($k -notmatch '^ssh-ed25519 ') { throw "neurosig-5070.pub does not look like an ed25519 public key" }
$user = $env:USERNAME
$admin = "C:\ProgramData\ssh\administrators_authorized_keys"
$home_keys = "C:\Users\$user\.ssh\authorized_keys"
New-Item -ItemType Directory -Force -Path "C:\Users\$user\.ssh" | Out-Null
[IO.File]::WriteAllText($admin, "$k`n", [Text.Encoding]::ASCII)
[IO.File]::WriteAllText($home_keys, "$k`n", [Text.Encoding]::ASCII)
icacls $admin /inheritance:r /grant "*S-1-5-32-544:F" /grant "SYSTEM:F" | Out-Null
icacls $home_keys /inheritance:r /grant "${user}:F" /grant "SYSTEM:F" | Out-Null
Restart-Service sshd
Write-Host "user:" (whoami)
Write-Host "admin group member:" ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
Write-Host "--- $admin"; Get-Content $admin; icacls $admin
Write-Host "--- $home_keys"; Get-Content $home_keys; icacls $home_keys
Write-Host "--- sshd:" (Get-Service sshd).Status
Write-Host "--- sshd_config key lines:"; Select-String -Path C:\ProgramData\ssh\sshd_config -Pattern 'PubkeyAuthentication|AuthorizedKeysFile|Match Group' | ForEach-Object { $_.Line }
