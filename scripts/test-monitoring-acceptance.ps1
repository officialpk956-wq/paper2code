param([switch]$Keep)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$project = 'p2c-monitor-' + ([guid]::NewGuid().ToString('N').Substring(0,12))
$compose = @('compose','-p',$project,'-f','monitoring/compose.acceptance.yml')
function Invoke-Docker([string[]]$ArgsList) {
    $old = $ErrorActionPreference
    try { $ErrorActionPreference = 'Continue'; & docker @ArgsList; if ($LASTEXITCODE -ne 0) { throw "Docker failed: exit $LASTEXITCODE" } }
    finally { $ErrorActionPreference = $old }
}
try {
    Invoke-Docker ($compose + @('up','-d'))
    Invoke-Docker ($compose + @('exec','-T','prometheus','/bin/promtool','check','rules','/etc/prometheus/rules.yml'))
    Invoke-Docker ($compose + @('exec','-T','alertmanager','/bin/amtool','check-config','/etc/alertmanager/alertmanager.yml'))
    Get-Content monitoring/acceptance.py -Raw | docker @compose exec -T fixture python -
    if ($LASTEXITCODE -ne 0) { throw 'Monitoring acceptance failed' }
    Write-Host 'MONITORING ACCEPTANCE PASS'
} finally {
    if ($Keep) { Write-Host "Retained isolated project: $project" }
    else { Invoke-Docker ($compose + @('down','--volumes')) }
}
