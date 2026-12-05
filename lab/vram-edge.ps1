# What Edge takes of the GPU's memory with one heavy page, no engine running: a fresh profile,
# a long page of text for 35 s, then a video page beside it for 45 s; every second the GPU memory
# counters of every process of this Edge (and of the card), then this Edge is closed.
param([string]$Out)
$profileDir = Join-Path $PSScriptRoot ("edge-profile-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
$edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe", "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
$flags = @("--user-data-dir=$profileDir", '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required', '--start-maximized')
$text = 'https://en.wikipedia.org/wiki/United_States'
$video = 'https://www.youtube.com/watch?v=aqz-KE-bpKQ'
function Get-Mine { Get-CimInstance Win32_Process -Filter "Name = 'msedge.exe'" | Where-Object { $_.CommandLine -like "*$profileDir*" } }
function Read-Sample([string]$phase, [double]$t) {
    $mine = @(Get-Mine)
    $pids = $mine | ForEach-Object { $_.ProcessId }
    $gpuPid = ($mine | Where-Object { $_.CommandLine -like '*--type=gpu-process*' } | Select-Object -First 1).ProcessId
    $s = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage', '\GPU Process Memory(*)\Shared Usage', '\GPU Adapter Memory(*)\Dedicated Usage', '\GPU Engine(*)\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples
    $of = { param($kind, $set) ($s | Where-Object { $_.Path -like "*\gpu process memory(*)\$kind" -and ($set -contains [int](($_.InstanceName -split '_')[1])) } | Measure-Object CookedValue -Sum).Sum }
    $ded = & $of 'dedicated usage' $pids; $sh = & $of 'shared usage' $pids
    $gded = & $of 'dedicated usage' @($gpuPid); $gsh = & $of 'shared usage' @($gpuPid)
    $card = ($s | Where-Object { $_.Path -like '*\gpu adapter memory(*)\dedicated usage' } | Measure-Object CookedValue -Maximum).Maximum
    $decode = ($s | Where-Object { $_.Path -like '*\gpu engine(*)\utilization percentage' -and $_.InstanceName -like "pid_$($gpuPid)_*engtype_videodecode*" } | Measure-Object CookedValue -Sum).Sum
    $gpu3d = ($s | Where-Object { $_.Path -like '*\gpu engine(*)\utilization percentage' -and $_.InstanceName -like "pid_$($gpuPid)_*engtype_3d*" } | Measure-Object CookedValue -Sum).Sum
    '{0} t {1,5:N1} s: {2} processes; Edge {3:N3} GB dedicated, {4:N3} shared; its GPU process (pid {5}) {6:N3} dedicated, {7:N3} shared, 3D {8:N0}%, video decode {9:N0}%; card {10:N3} GB dedicated' -f $phase, $t, $pids.Count, ($ded / 1e9), ($sh / 1e9), $gpuPid, ($gded / 1e9), ($gsh / 1e9), $gpu3d, $decode, ($card / 1e9)
}
$t0 = Get-Date
$before = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Maximum
'before Edge: card {0:N3} GB dedicated' -f ($before.Maximum / 1e9) | Tee-Object -FilePath $Out
Start-Process -FilePath $edge -ArgumentList ($flags + @($text))
while (((Get-Date) - $t0).TotalSeconds -lt 35) { Start-Sleep -Milliseconds 700; Read-Sample 'text ' ((Get-Date) - $t0).TotalSeconds | Tee-Object -FilePath $Out -Append }
Start-Process -FilePath $edge -ArgumentList ($flags + @($video))
while (((Get-Date) - $t0).TotalSeconds -lt 80) { Start-Sleep -Milliseconds 700; Read-Sample 'video' ((Get-Date) - $t0).TotalSeconds | Tee-Object -FilePath $Out -Append }
Get-Mine | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 3
$after = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Maximum
'after Edge closed: card {0:N3} GB dedicated; Edge processes left: {1}' -f ($after.Maximum / 1e9), @(Get-Mine).Count | Tee-Object -FilePath $Out -Append
Remove-Item -Recurse -Force $profileDir -ErrorAction SilentlyContinue
