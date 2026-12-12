# QIR-BF16-1.2 宿主机侧独立观察者（Windows PowerShell，独立于 WSL 存活）
# 1Hz 采样：GPU 引擎利用率 + 可用 commit + 时间戳，追加 JSONL。
# 用途：GPU 实验期间留档；日志时间隙 = 机器无响应窗口（挂死取证）。
# 注意：监控轮询不是绝对防死机机制（任务书 §8.4 红线）。
#
# 用法： powershell -NoProfile -ExecutionPolicy Bypass -File host_observer.ps1 -DurationMin 30 -Tag E0007

param(
  [int]$DurationMin = 30,
  [string]$Tag = "obs",
  [string]$OutDir = "C:\Users\Rocm\Desktop\Meng\repo\deliverables\QIR-BF16-1.2\evidence_index\host_observer"
)
$ErrorActionPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$out = Join-Path $OutDir ("{0}_{1}.jsonl" -f (Get-Date -Format 'yyyyMMdd_HHmmss'), $Tag)

# GPU 利用率计数器（Windows GPU 引擎计数器；无独占显存计数器，用利用率+commit 近似）
$ctr = '\GPU Engine(*engtype_3D)\Utilization Percentage'
$deadline = (Get-Date).AddMinutes($DurationMin)
$sw = [System.Diagnostics.Stopwatch]::StartNew()

while ((Get-Date) -lt $deadline) {
  $t = Get-Date -Format o
  $gpuUtil = 0.0
  try {
    $samples = (Get-Counter -Counter $ctr -SampleInterval 1 -MaxSamples 1).CounterSamples |
      Where-Object { $_.CookedValue -gt 0 }
    if ($samples) { $gpuUtil = [math]::Round((($samples | Measure-Object CookedValue -Sum).Sum), 1) }
  } catch { $gpuUtil = -1 }
  $os = Get-CimInstance Win32_OperatingSystem
  $commitFree = [math]::Round($os.FreeVirtualMemory / 1MB, 2)
  $rec = [pscustomobject]@{
    ts = $t; gpu_util_pct = $gpuUtil;
    commit_free_gib = $commitFree
  }
  Add-Content -Path $out -Value ($rec | ConvertTo-Json -Compress)
  Start-Sleep -Milliseconds 900
}
Write-Host "OBSERVER_DONE $out"
