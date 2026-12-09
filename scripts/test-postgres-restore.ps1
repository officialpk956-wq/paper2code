# Isolated PostgreSQL restore acceptance; run from your Docker-enabled PowerShell.
$ErrorActionPreference = 'Stop'
$container = 'p2c-postgres-test'
$source = 'p2c_ci'
$suffix = [guid]::NewGuid().ToString('N').Substring(0,12)
$target = "p2c_ci_restore_$suffix"
$archive = "/tmp/$target.dump"
function Invoke-TestDocker {
    & docker exec $container @args
    if ($LASTEXITCODE -ne 0) { throw "Docker test operation failed ($LASTEXITCODE)" }
}
Invoke-TestDocker pg_isready -U p2c -d $source
$identity = Invoke-TestDocker psql -X -At -U p2c -d $source -c 'SELECT current_database()'
if ($identity -ne $source) { throw 'Unexpected source database' }
$revision = Invoke-TestDocker psql -X -At -U p2c -d $source -c 'SELECT version_num FROM alembic_version'
if ($revision -ne 'v3w4x5y6z7a8') { throw "Unexpected migration revision: $revision" }
$started = Get-Date
Invoke-TestDocker pg_dump -U p2c -d $source --format=custom --no-password --file=$archive
Invoke-TestDocker pg_restore --list $archive | Out-Null
Invoke-TestDocker sha256sum $archive
Invoke-TestDocker createdb -U p2c $target
Invoke-TestDocker pg_restore -U p2c --exit-on-error --no-owner -d $target $archive
$restored = Invoke-TestDocker psql -X -At -U p2c -d $target -c 'SELECT version_num FROM alembic_version'
if ($restored -ne $revision) { throw 'Restored migration revision mismatch' }
$query = "SELECT count(*) FROM information_schema.tables WHERE table_schema='public' AND table_type='BASE TABLE'"
$before = Invoke-TestDocker psql -X -At -U p2c -d $source -c $query
$after = Invoke-TestDocker psql -X -At -U p2c -d $target -c $query
if ($before -ne $after) { throw 'Restored table count mismatch' }
foreach ($table in @('users','papers','learner_progress','tasks','usage_log')) {
    $a = Invoke-TestDocker psql -X -At -U p2c -d $source -c "SELECT count(*) FROM $table"
    $b = Invoke-TestDocker psql -X -At -U p2c -d $target -c "SELECT count(*) FROM $table"
    if ($a -ne $b) { throw "Row count mismatch in $table" }
}
Write-Host "RESTORE PASS: $target; revision=$restored; tables=$after; elapsed=$(((Get-Date)-$started).TotalSeconds) seconds"
Write-Host 'The isolated restored database and archive are retained for inspection.'
