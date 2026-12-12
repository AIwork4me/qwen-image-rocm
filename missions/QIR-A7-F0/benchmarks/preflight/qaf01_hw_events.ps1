$boot = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime
Write-Output ("LastBoot: " + $boot)
$events = Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=$boot} -ErrorAction SilentlyContinue |
  Where-Object { $_.ProviderName -match 'WHEA|amdkmdag|dxgkrnl|Display|BugCheck|Kernel-Power|EventLog' -or $_.Id -in @(141,179,6008,1001,18,19,41,1074) } |
  Select-Object TimeCreated, Id, ProviderName, LevelDisplayName
if ($events) { $events | Format-Table -AutoSize | Out-String -Width 160 } else { Write-Output "NO matching hardware/GPU events since boot" }
