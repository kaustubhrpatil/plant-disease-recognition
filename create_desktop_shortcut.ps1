$Shell = New-Object -ComObject WScript.Shell
$DesktopPath = [Environment]::GetFolderPath('Desktop')
$ShortcutPath = Join-Path $DesktopPath 'Plant Disease App.lnk'
$TargetPath = Join-Path $PSScriptRoot 'run_app.bat'
$IconPath = Join-Path $PSScriptRoot 'home_page.jpeg'

$Shortcut = $Shell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $TargetPath
$Shortcut.WorkingDirectory = $PSScriptRoot
$Shortcut.IconLocation = $IconPath
$Shortcut.Save()
Write-Host "Desktop shortcut created: $ShortcutPath"
