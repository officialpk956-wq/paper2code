param([switch]$Keep)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$project = 'p2c-chaos-' + [guid]::NewGuid().ToString('N').Substring(0,12)
$compose = @('compose','-p',$project,'-f','docker-compose.acceptance.yml','-f','docker-compose.phase27.yml','--profile','recovery')
function Compose {
    $previous = $ErrorActionPreference
    try { $ErrorActionPreference = 'Continue'; & docker @compose @args; $code = $LASTEXITCODE }
    finally { $ErrorActionPreference = $previous }
    if ($code -ne 0) { throw "Compose failed ($code): $($args -join ' ')" }
}
function Wait-Health([int]$Expected, [int]$Seconds=120) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while ($timer.Elapsed.TotalSeconds -lt $Seconds) {
        try { $output = Compose exec -T api python -m scripts.phase27_readiness_probe; if (($output | Select-Object -Last 1) -eq "$Expected") { return [math]::Round($timer.Elapsed.TotalSeconds,2) } } catch { }
        Start-Sleep -Seconds 2
    }
    throw "Readiness did not reach $Expected within $Seconds seconds"
}
try {
    Compose up -d --build postgres redis qdrant api recovery-worker
    $null = Wait-Health 200 240
    # Store only a synthetic marker in the new disposable database.
    Compose exec -T postgres psql -U p2c -d p2c_ci -v ON_ERROR_STOP=1 -c 'CREATE TABLE phase27_marker (id integer PRIMARY KEY); INSERT INTO phase27_marker VALUES (1);'
    foreach ($dependency in @('postgres','redis')) {
        Compose stop $dependency
        $down = Wait-Health 503
        $timer = [Diagnostics.Stopwatch]::StartNew()
        Compose start $dependency
        $null = Wait-Health 200
        $rto = [math]::Round($timer.Elapsed.TotalSeconds,2)
        Write-Host "OUTAGE PASS: $dependency detected in ${down}s; recovered in ${rto}s"
    }
    $marker = Compose exec -T postgres psql -U p2c -d p2c_ci -At -v ON_ERROR_STOP=1 -c 'SELECT count(*) FROM phase27_marker WHERE id=1;'
    if (($marker | Select-Object -Last 1) -ne '1') { throw 'Committed marker missing' }
    Write-Host 'COMMITTED MARKER SURVIVED PASS'
    Compose exec -T recovery-worker python -m scripts.celery_recovery_probe
    Write-Host 'PHASE 27 CHAOS ACCEPTANCE PASS'
} finally {
    if ($Keep) { Write-Host "Retained isolated project: $project" }
    else { Compose down --volumes }
}
