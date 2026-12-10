# Register the two weekday Quant_Agent pushes (Asia/Taipei):
# 1) 13:00 light-change snapshot.
# 2) 20:30 after-close analysis.
# Run once (Admin PowerShell recommended):
#   powershell -ExecutionPolicy Bypass -File scripts/register_windows_task.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) {
    $python = (Get-Command py -ErrorAction SilentlyContinue).Source
}
if (-not $python) {
    Write-Error "找不到 python，請先安裝並加入 PATH"
}

$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew
$days = @("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
$scriptPath = "`"$root\scripts\daily_notify.py`""

$taskNames = @(
    "QuantAgentIntradayNotify",
    "QuantAgentTriggerMorning",
    "QuantAgentTriggerAfternoon",
    "QuantAgentFixedOpen",
    "QuantAgentFixedMidday",
    "QuantAgentFixedClose",
    "QuantAgentIntraday1300",
    "QuantAgentClose2030"
)
foreach ($name in $taskNames + @("QuantAgentDailyNotify")) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
}

function Register-QuantTask($name, $arguments, $trigger) {
    $action = New-ScheduledTaskAction -Execute $python -Argument $arguments -WorkingDirectory $root
    Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
}

Register-QuantTask "QuantAgentIntraday1300" "$scriptPath --slot intraday" (
    New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At 13:00
)
Register-QuantTask "QuantAgentClose2030" "$scriptPath --slot close" (
    New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At 20:30
)

Write-Host "OK: 已註冊 13:00 盤中快照（燈號有變化才推）"
Write-Host "OK: 已註冊 20:30 收盤後分析（總覽與翻身／紅旗）"
Write-Host "休市日由腳本略過。測試: python `"$root\scripts\daily_notify.py`" --slot close --dry-run"
Write-Host "刪除: 請移除 QuantAgentIntraday1300 與 QuantAgentClose2030"
