param([ValidatePattern('^p2c-acceptance-[0-9a-f]{12}$')][string]$ResumeProject)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$project = if ($ResumeProject) { $ResumeProject } else { 'p2c-acceptance-' + [guid]::NewGuid().ToString('N').Substring(0,12) }
function Compose {
    $previous = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & docker compose -p $project -f docker-compose.acceptance.yml --profile recovery @args
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $previous }
    if ($code -ne 0) { throw "Compose failed ($code): $($args -join ' ')" }
}
try {
    if ($ResumeProject) { Compose up -d --no-build --no-deps flower; Compose ps } else { Compose up -d --build postgres redis qdrant api worker beat flower nginx recovery-worker }
    $ready = $false
    for ($i=0; $i -lt 90; $i++) {
        # PowerShell 5.1 treats native stderr as a terminating error under Stop.
        $previous = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            $probe = & docker compose -p $project -f docker-compose.acceptance.yml exec -T api python -c "import urllib.request; urls=['http://localhost:8000/api/health/live','http://localhost:8000/api/health/ready','http://localhost:8000/api/health/celery','http://qdrant:6333/healthz','http://flower:5555/flower/healthcheck']; [(print(u,flush=True),urllib.request.urlopen(u,timeout=5).close()) for u in urls]; urllib.request.urlopen(urllib.request.Request('http://nginx/api/health/live',headers={'Host':'localhost'}),timeout=5).close()" 2>&1
            $probeExit = $LASTEXITCODE
        } finally { $ErrorActionPreference = $previous }
        if ($probeExit -eq 0) { $ready = $true; break }
        if ($i % 5 -eq 0) { Write-Host "Readiness attempt $($i+1): $($probe -join ' ')" }
        Start-Sleep -Seconds 3
    }
    if (-not $ready) { Compose ps; Compose logs --tail 80 api worker beat flower nginx qdrant; throw 'Stack readiness timed out' }
    Compose exec -T beat python -c "import os; assert b'beat' in open('/proc/1/cmdline','rb').read()"
    Compose exec -T api python -c "from backend.celery_app import celery_app; from backend.queue_config import QUEUE_NAMES; queues=celery_app.control.inspect(timeout=5).active_queues() or {}; assert any(set(QUEUE_NAMES) <= {q['name'] for q in items} for items in queues.values()), queues"
    Compose ps
    Write-Host 'STACK PASS: API, PostgreSQL, Redis, Qdrant, Celery, Beat, Flower and Nginx'
    Compose exec -T recovery-worker python -m scripts.celery_recovery_probe
} finally {
    Write-Host "Isolated project retained for inspection: $project"
    Write-Host "Cleanup: docker compose -p $project -f docker-compose.acceptance.yml --profile recovery down --volumes"
}
