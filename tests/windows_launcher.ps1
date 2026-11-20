param([Parameter(Mandatory)][string]$Application)
$ErrorActionPreference = 'Stop'
$exe = Join-Path $Application 'Scalerina.exe'
$python = Join-Path $Application '_internal/runtime/python/pythonw.exe'
function Get-AppWindow {
    Get-Process pythonw -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -eq $python -and $_.MainWindowTitle -like 'Scalerina*' }
}
function Wait-Window([scriptblock]$query) {
    $deadline = [DateTime]::UtcNow.AddSeconds(45)
    do {
        $found = & $query
        if ($found) { return $found }
        Start-Sleep -Milliseconds 200
    } while ([DateTime]::UtcNow -lt $deadline)
    throw 'Expected Scalerina window did not appear.'
}
if ([Reflection.AssemblyName]::GetAssemblyName($exe).Name -ne 'Scalerina') {
    throw 'Unexpected launcher assembly.'
}
foreach ($tool in @('ffmpeg.exe','ffprobe.exe')) {
    if (!(Test-Path (Join-Path $Application ("_internal/tools/" + $tool)))) {
        throw "Missing ready-to-run tool $tool"
    }
}
if (Test-Path (Join-Path $Application '_internal/ffmpeg.7z')) { throw 'Unexpected nested archive.' }
if (Test-Path (Join-Path $Application 'settings.json')) { throw 'First-launch test requires fresh settings.' }
$fresh = Start-Process $exe -WorkingDirectory $env:RUNNER_TEMP -PassThru
try {
    $window = Wait-Window { Get-AppWindow }
    if (!$window.CloseMainWindow() -or !$fresh.WaitForExit(10000) -or $fresh.ExitCode -ne 0) {
        throw 'Closing immediately after first launch did not exit cleanly.'
    }
} finally {
    Get-Process pythonw -ErrorAction SilentlyContinue | Where-Object Path -eq $python | Stop-Process -Force
    if (!$fresh.HasExited) { $fresh.Kill() }
}
Write-Host 'Closed a fresh installation immediately and released the launcher.'
$first = Start-Process $exe -WorkingDirectory $env:RUNNER_TEMP -PassThru
$second = $null
try {
    $app = Wait-Window { Get-AppWindow }
    $second = Start-Process $exe -WorkingDirectory $env:RUNNER_TEMP -PassThru
    $notice = Wait-Window {
        $second.Refresh()
        if ($second.MainWindowTitle -eq 'Scalerina') { $second }
    }
    if (@(Get-AppWindow).Count -ne 1) { throw 'More than one GUI started.' }
    if (!$notice.CloseMainWindow() -or !$second.WaitForExit(10000) -or $second.ExitCode -ne 0) {
        throw 'The second launch did not exit cleanly.'
    }
    if (!$app.CloseMainWindow() -or !$first.WaitForExit(20000) -or $first.ExitCode -ne 0) {
        throw 'The application did not exit cleanly.'
    }
    Write-Host 'Packaged C# launcher opened the GUI, prevented a second instance and exited normally.'
} finally {
    if ($second -and !$second.HasExited) { $second.Kill() }
    Get-Process pythonw -ErrorAction SilentlyContinue | Where-Object Path -eq $python | Stop-Process -Force
    if (!$first.HasExited) { $first.Kill() }
}
