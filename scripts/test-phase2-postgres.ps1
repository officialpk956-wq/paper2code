# Run only against a new disposable PostgreSQL container, never production.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
function Invoke-Checked { param([string]$Program, [string[]]$Arguments) & $Program @Arguments; if ($LASTEXITCODE -ne 0) { throw "$Program failed (exit $LASTEXITCODE)" } }
Invoke-Checked docker @('info','--format','{{.ServerVersion}}')
$container = 'p2c-phase2-' + [guid]::NewGuid().ToString('N').Substring(0,12)
$password = [guid]::NewGuid().ToString('N')
$python = if (Test-Path '.venv/Scripts/python.exe') { (Resolve-Path '.venv/Scripts/python.exe').Path } else { 'python' }
$oldDb = $env:DATABASE_URL; $oldCI = $env:P2C_CI_POSTGRES_URL; $oldEnv = $env:ENVIRONMENT
$created = $false
try {
    Invoke-Checked docker @('run','-d','--name',$container,'-p','127.0.0.1::5432','-e','POSTGRES_USER=p2c','-e',"POSTGRES_PASSWORD=$password",'-e','POSTGRES_DB=p2c_ci','postgres:16-alpine')
    $created = $true
    # Inspect Docker's structured binding rather than parsing CLI display output.
    $port = $null
    for ($i=0; $i -lt 15; $i++) {
        $raw = & docker inspect --format '{{json .NetworkSettings.Ports}}' $container
        if ($LASTEXITCODE -ne 0) { throw 'Docker inspect failed' }
        $bindings = ($raw | Out-String | ConvertFrom-Json).'5432/tcp'
        $binding = @($bindings | Where-Object { $_.HostIp -eq '127.0.0.1' -and $_.HostPort -match '^\d+$' }) | Select-Object -First 1
        if ($null -ne $binding) { $port = [int]$binding.HostPort; break }
        Start-Sleep -Seconds 1
    }
    if (-not $port -or $port -gt 65535) { throw 'Expected an assigned loopback-only PostgreSQL port; no safe binding found' }
    Write-Host "PostgreSQL test port: $port"
    $ready = $false
    for ($i=0; $i -lt 60; $i++) {
        & docker exec $container pg_isready -U p2c -d p2c_ci *> $null
        if ($LASTEXITCODE -eq 0) { $ready = $true; break }
        Start-Sleep -Seconds 2
    }
    if (-not $ready) { throw 'PostgreSQL did not become ready' }
    $env:DATABASE_URL = "postgresql+psycopg2://p2c:${password}@127.0.0.1:${port}/p2c_ci"
    $env:P2C_CI_POSTGRES_URL = $env:DATABASE_URL
    $env:ENVIRONMENT = 'test'
    Invoke-Checked $python @('-m','alembic','upgrade','head')
    Invoke-Checked $python @('-m','pytest','--noconftest','tests/test_phase7_postgres.py','-q','--junitxml=phase2-postgres-evidence.xml')
    [xml]$evidence = Get-Content phase2-postgres-evidence.xml -Raw
    $cases = @($evidence.SelectNodes('//testcase'))
    if ($cases.Count -ne 2 -or $evidence.SelectNodes('//testcase/skipped | //testcase/failure | //testcase/error').Count -ne 0) { throw 'PostgreSQL acceptance evidence incomplete' }
    Write-Host 'PASS: both PostgreSQL integration tests executed successfully.'
} finally {
    $env:DATABASE_URL = $oldDb; $env:P2C_CI_POSTGRES_URL = $oldCI; $env:ENVIRONMENT = $oldEnv
    if ($created) { & docker rm -f $container | Out-Null }
}
