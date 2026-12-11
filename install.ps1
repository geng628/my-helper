# My Helper v2 one-line installer, upgrader, and login helper for Windows PowerShell (5.1+ / 7+).
# Kept strictly ASCII so Windows PowerShell 5.1 `irm ... | iex` never mis-decodes UTF-8 without BOM.
# Wrapped in a child scriptblock so `irm ... | iex` never leaks StrictMode, ErrorActionPreference, or helper functions.
# Usage: irm https://raw.githubusercontent.com/geng628/my-helper/main/install.ps1 | iex

param(
    [string]$Dir = "",
    [string]$Port = "",
    [switch]$Login,
    [switch]$NoPull,
    [switch]$NoOpen,
    [switch]$RefreshCompose,
    [switch]$Help
)

& {
    param(
        [string]$Dir = "",
        [string]$Port = "",
        [switch]$Login,
        [switch]$NoPull,
        [switch]$NoOpen,
        [switch]$RefreshCompose,
        [switch]$Help
    )

    Set-StrictMode -Version Latest
    $ErrorActionPreference = "Stop"

    function Write-Info {
        param([string]$Message)
        Write-Host "[my-helper] $Message"
    }

    function Write-WarnLine {
        param([string]$Message)
        Write-Warning "[my-helper] $Message"
    }

    function Show-Usage {
        @"
My Helper v2 one-line launcher (Docker read-only sandbox)

Usage:
  irm https://raw.githubusercontent.com/geng628/my-helper/main/install.ps1 | iex
  .\install.ps1 [-Dir <path>] [-Port <port>] [-Login] [-NoPull] [-NoOpen] [-RefreshCompose]

Environment overrides (useful with irm | iex):
  MY_HELPER_DIR               Install directory (default: `$HOME\my-helper)
  MY_HELPER_PORT              Local loopback port (default: 8765)
  MY_HELPER_COMPOSE_URL       Override compose.yaml URL
  MY_HELPER_NO_OPEN=1         Print login URL without opening browser
  MY_HELPER_NO_PULL=1         Skip docker compose pull
  MY_HELPER_REFRESH_COMPOSE=1 Overwrite existing compose.yaml
"@
    }

    function Test-ValidPort {
        param([string]$Value)
        if ([string]::IsNullOrWhiteSpace($Value)) {
            return $false
        }
        if ($Value -notmatch '^[1-9][0-9]{0,4}$') {
            return $false
        }
        $parsed = 0
        if (-not [int]::TryParse($Value, [ref]$parsed)) {
            return $false
        }
        return ($parsed -ge 1 -and $parsed -le 65535)
    }

    function Invoke-Docker {
        param(
            [string[]]$Arguments,
            [switch]$AllowFailure,
            [switch]$CaptureOutput
        )
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            if ($CaptureOutput) {
                $output = & docker @Arguments 2>&1
                $code = $LASTEXITCODE
                $lines = if ($null -eq $output) {
                    @()
                }
                else {
                    @($output | Where-Object { $null -ne $_ } | ForEach-Object { $_.ToString() })
                }
                if (-not $AllowFailure -and $code -ne 0) {
                    $joined = $lines -join "`n"
                    throw "docker $($Arguments -join ' ') failed (exit $code): $joined"
                }
                return [PSCustomObject]@{
                    ExitCode = $code
                    Lines    = $lines
                }
            }
            else {
                & docker @Arguments | Out-Host
                $code = $LASTEXITCODE
                if (-not $AllowFailure -and $code -ne 0) {
                    throw "docker $($Arguments -join ' ') failed (exit $code)."
                }
                return [PSCustomObject]@{
                    ExitCode = $code
                    Lines    = @()
                }
            }
        }
        finally {
            $ErrorActionPreference = $prevPref
        }
    }

    function Read-EnvPort {
        param([string]$EnvFile)
        if (-not (Test-Path -LiteralPath $EnvFile)) {
            return ""
        }
        $found = ""
        $rawLines = @(Get-Content -LiteralPath $EnvFile -Encoding UTF8 | Where-Object { $null -ne $_ })
        foreach ($rawLine in $rawLines) {
            $trim = $rawLine.Trim()
            if ([string]::IsNullOrEmpty($trim) -or $trim.StartsWith("#")) {
                continue
            }
            if ($trim -match '^(?:export\s+)?MY_HELPER_PORT=(.*)$') {
                $val = $Matches[1].Trim()
                if ($val.StartsWith('"')) {
                    if ($val -match '^"([^"]*)"(?:\s*(?:#.*)?)?$') {
                        $val = $Matches[1]
                    }
                }
                elseif ($val.StartsWith("'")) {
                    if ($val -match "^'([^']*)'(?:\s*(?:#.*)?)?$") {
                        $val = $Matches[1]
                    }
                }
                else {
                    $val = ($val -replace '\s+#.*$', '').Trim()
                }
                $found = $val
            }
        }
        return $found
    }

    function Set-EnvPort {
        param(
            [string]$EnvFile,
            [string]$PortValue
        )
        $parent = Split-Path -Parent $EnvFile
        $tmpFile = Join-Path $parent (".env.tmp." + [Guid]::NewGuid().ToString("N"))
        $outLines = New-Object System.Collections.Generic.List[string]
        $updated = $false

        try {
            if (Test-Path -LiteralPath $EnvFile) {
                $existingLines = @(Get-Content -LiteralPath $EnvFile -Encoding UTF8 | Where-Object { $null -ne $_ })
                foreach ($rawLine in $existingLines) {
                    $trim = $rawLine.Trim()
                    if ($trim -match '^(?:export\s+)?MY_HELPER_PORT=') {
                        if (-not $updated) {
                            $outLines.Add("MY_HELPER_PORT=$PortValue")
                            $updated = $true
                        }
                    }
                    else {
                        $outLines.Add($rawLine)
                    }
                }
            }
            if (-not $updated) {
                $outLines.Add("MY_HELPER_PORT=$PortValue")
            }

            $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
            [System.IO.File]::WriteAllLines($tmpFile, $outLines, $utf8NoBom)
            Move-Item -LiteralPath $tmpFile -Destination $EnvFile -Force
        }
        catch {
            if (Test-Path -LiteralPath $tmpFile) {
                Remove-Item -LiteralPath $tmpFile -Force -ErrorAction SilentlyContinue
            }
            throw
        }
    }

    function Test-PortInUse {
        param([int]$PortNumber)
        $client = $null
        try {
            $client = New-Object System.Net.Sockets.TcpClient
            $ar = $client.BeginConnect([System.Net.IPAddress]::Loopback, $PortNumber, $null, $null)
            if ($ar.AsyncWaitHandle.WaitOne(200, $false)) {
                $client.EndConnect($ar)
                return $true
            }
        }
        catch {
            # Connect failed; verify with bind check below.
        }
        finally {
            if ($null -ne $client) {
                $client.Dispose()
            }
        }

        $listener = $null
        try {
            $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $PortNumber)
            $listener.Start()
            return $false
        }
        catch {
            return $true
        }
        finally {
            if ($null -ne $listener) {
                $listener.Stop()
            }
        }
    }

    function Find-AvailablePort {
        param(
            [int]$StartPort,
            [int]$MaxPort = 8865
        )
        for ($p = $StartPort; $p -le $MaxPort; $p++) {
            if (-not (Test-PortInUse -PortNumber $p)) {
                return [string]$p
            }
        }
        return ""
    }

    function Assert-DockerReady {
        $cmd = Get-Command docker -ErrorAction SilentlyContinue
        if ($null -eq $cmd) {
            throw "Docker is not installed. Please install Docker Desktop first: https://docs.docker.com/desktop/setup/install/windows-install/"
        }

        $composeVer = Invoke-Docker -Arguments @("compose", "version") -AllowFailure -CaptureOutput
        if ($composeVer.ExitCode -ne 0) {
            throw "Docker Compose v2 ('docker compose') is not available. Please update Docker Desktop."
        }

        $info = Invoke-Docker -Arguments @("info") -AllowFailure -CaptureOutput
        if ($info.ExitCode -ne 0) {
            throw "Docker daemon is not running. Please open Docker Desktop and wait until it is ready, then retry."
        }
    }

    function Save-ComposeFile {
        param(
            [string]$Url,
            [string]$Destination
        )
        $parent = Split-Path -Parent $Destination
        $tmpFile = Join-Path $parent (".compose.yaml.tmp." + [Guid]::NewGuid().ToString("N"))
        try {
            if (-not ([Net.ServicePointManager]::SecurityProtocol -band [Net.SecurityProtocolType]::Tls12)) {
                [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            }
            Invoke-WebRequest -Uri $Url -OutFile $tmpFile -UseBasicParsing
            $content = Get-Content -LiteralPath $tmpFile -Raw -Encoding UTF8
            if ([string]::IsNullOrWhiteSpace($content) -or ($content -notmatch 'my-helper:')) {
                throw "Downloaded compose.yaml looks invalid from $Url"
            }
            Move-Item -LiteralPath $tmpFile -Destination $Destination -Force
        }
        catch {
            if (Test-Path -LiteralPath $tmpFile) {
                Remove-Item -LiteralPath $tmpFile -Force -ErrorAction SilentlyContinue
            }
            throw "Failed to download compose.yaml from $Url : $($_.Exception.Message)"
        }
    }

    function Get-ContainerReadyStatus {
        param([string]$ContainerId)
        $res = Invoke-Docker -Arguments @("inspect", "--format", "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}", $ContainerId) -AllowFailure -CaptureOutput
        $status = ($res.Lines | Select-Object -First 1)
        if ([string]::IsNullOrWhiteSpace($status)) {
            return "unknown"
        }
        return $status.Trim()
    }

    function Wait-ContainerHealthy {
        param([string]$ContainerId)
        for ($i = 0; $i -lt 60; $i++) {
            $status = Get-ContainerReadyStatus -ContainerId $ContainerId
            if ($status -eq "healthy" -or $status -eq "running") {
                return $true
            }
            if ($status -eq "unhealthy" -or $status -eq "exited" -or $status -eq "dead") {
                return $false
            }
            Start-Sleep -Seconds 1
        }
        return $false
    }

    function Start-MyHelperAndWait {
        $helpRes = Invoke-Docker -Arguments @("compose", "up", "--help") -AllowFailure -CaptureOutput
        $supportsWaitTimeout = ($helpRes.Lines -join "`n") -match '--wait-timeout'

        if ($supportsWaitTimeout) {
            $upRes = Invoke-Docker -Arguments @("compose", "up", "-d", "--wait", "--wait-timeout", "90") -AllowFailure
            if ($upRes.ExitCode -ne 0) {
                Write-WarnLine "Container failed to become healthy. Recent logs:"
                Invoke-Docker -Arguments @("compose", "logs", "--tail=30", "my-helper") -AllowFailure | Out-Null
                throw "My Helper failed to start. See logs above."
            }
            return
        }

        Invoke-Docker -Arguments @("compose", "up", "-d") | Out-Null
        $psRes = Invoke-Docker -Arguments @("compose", "ps", "-q", "my-helper") -AllowFailure -CaptureOutput
        $cid = ($psRes.Lines | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -First 1)
        if ([string]::IsNullOrWhiteSpace($cid) -or -not (Wait-ContainerHealthy -ContainerId $cid.Trim())) {
            Write-WarnLine "Container health check timed out. Recent logs:"
            Invoke-Docker -Arguments @("compose", "logs", "--tail=30", "my-helper") -AllowFailure | Out-Null
            throw "My Helper did not become ready in time. See logs above."
        }
    }

    if ($Help) {
        Show-Usage
        return
    }

    $installDir = if (-not [string]::IsNullOrWhiteSpace($Dir)) {
        $Dir
    }
    elseif (-not [string]::IsNullOrWhiteSpace($env:MY_HELPER_DIR)) {
        $env:MY_HELPER_DIR
    }
    else {
        Join-Path $HOME "my-helper"
    }

    $composeUrl = if (-not [string]::IsNullOrWhiteSpace($env:MY_HELPER_COMPOSE_URL)) {
        $env:MY_HELPER_COMPOSE_URL
    }
    else {
        "https://raw.githubusercontent.com/geng628/my-helper/main/compose.yaml"
    }

    $explicitPort = if (-not [string]::IsNullOrWhiteSpace($Port)) {
        $Port
    }
    elseif (-not [string]::IsNullOrWhiteSpace($env:MY_HELPER_PORT)) {
        $env:MY_HELPER_PORT
    }
    else {
        ""
    }

    $skipOpen = $NoOpen.IsPresent -or ($env:MY_HELPER_NO_OPEN -eq "1")
    $skipPull = $NoPull.IsPresent -or $Login.IsPresent -or ($env:MY_HELPER_NO_PULL -eq "1")
    $forceRefresh = $RefreshCompose.IsPresent -or ($env:MY_HELPER_REFRESH_COMPOSE -eq "1")

    if (-not [string]::IsNullOrWhiteSpace($explicitPort)) {
        if (-not (Test-ValidPort -Value $explicitPort)) {
            throw "Invalid port: $explicitPort (must be an integer between 1 and 65535)."
        }
    }

    Assert-DockerReady

    if (-not (Test-Path -LiteralPath $installDir)) {
        New-Item -ItemType Directory -Path $installDir -Force | Out-Null
    }
    # Normalize to absolute filesystem path so Push-Location and .NET File APIs always agree.
    $installDir = (Resolve-Path -LiteralPath $installDir).ProviderPath

    $composeFile = Join-Path $installDir "compose.yaml"
    $envFile = Join-Path $installDir ".env"

    if (-not (Test-Path -LiteralPath $composeFile) -or $forceRefresh) {
        Write-Info "Downloading compose.yaml into $installDir ..."
        Save-ComposeFile -Url $composeUrl -Destination $composeFile
    }
    else {
        Write-Info "Found existing $composeFile; preserving your local customizations."
    }

    $prevEnvPort = $env:MY_HELPER_PORT
    Push-Location -LiteralPath $installDir
    try {
        $psRes = Invoke-Docker -Arguments @("compose", "ps", "-q", "my-helper") -AllowFailure -CaptureOutput
        $existingCid = ($psRes.Lines | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -First 1)
        $existingReady = $false
        $existingRunning = $false
        if (-not [string]::IsNullOrWhiteSpace($existingCid)) {
            $existingStatus = Get-ContainerReadyStatus -ContainerId $existingCid.Trim()
            if ($existingStatus -eq "healthy" -or $existingStatus -eq "running") {
                $existingReady = $true
                $existingRunning = $true
            }
            elseif ($existingStatus -eq "starting" -or $existingStatus -eq "restarting" -or $existingStatus -eq "unhealthy") {
                $existingRunning = $true
            }
        }

        $envPort = Read-EnvPort -EnvFile $envFile
        if (-not [string]::IsNullOrWhiteSpace($envPort)) {
            if (-not (Test-ValidPort -Value $envPort)) {
                throw "Invalid MY_HELPER_PORT in $envFile : $envPort (must be an integer between 1 and 65535)."
            }
        }

        $activePort = "8765"
        $needSaveEnvPort = $false
        $autoPortMsg = ""
        if (-not [string]::IsNullOrWhiteSpace($explicitPort)) {
            $activePort = $explicitPort
            if ($envPort -ne $explicitPort) {
                $needSaveEnvPort = $true
            }
        }
        elseif (-not [string]::IsNullOrWhiteSpace($envPort)) {
            $activePort = $envPort
        }
        elseif (-not $existingRunning) {
            if (Test-PortInUse -PortNumber 8765) {
                $autoPort = Find-AvailablePort -StartPort 8766 -MaxPort 8865
                if ([string]::IsNullOrWhiteSpace($autoPort)) {
                    throw "Ports 8765-8865 are all in use. Set MY_HELPER_PORT to a free port and retry."
                }
                $activePort = $autoPort
                $needSaveEnvPort = $true
                $autoPortMsg = "Port 8765 is already in use; switched to $autoPort and saved to $envFile."
            }
        }

        $env:MY_HELPER_PORT = $activePort

        if (-not $skipPull) {
            Write-Info "Pulling latest image..."
            Invoke-Docker -Arguments @("compose", "pull") | Out-Null
        }

        if ($Login.IsPresent -and $existingReady -and [string]::IsNullOrWhiteSpace($explicitPort)) {
            Write-Info "Service is healthy and running; generating a fresh one-time login URL..."
        }
        else {
            Write-Info "Starting My Helper and waiting for health check..."
            Start-MyHelperAndWait
        }

        # Persist port into .env only after container startup succeeds so failed ports never corrupt .env.
        if ($needSaveEnvPort) {
            Set-EnvPort -EnvFile $envFile -PortValue $activePort
            if (-not [string]::IsNullOrWhiteSpace($autoPortMsg)) {
                Write-Info $autoPortMsg
            }
            else {
                Write-Info "Saved MY_HELPER_PORT=$activePort to $envFile."
            }
        }

        $loginRes = Invoke-Docker -Arguments @("compose", "exec", "-T", "my-helper", "python", "scripts/web_chat.py", "--login-url") -CaptureOutput
        $loginUrl = ($loginRes.Lines | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '^http://127\.0\.0\.1:[0-9]+/' } | Select-Object -First 1)
        if ([string]::IsNullOrWhiteSpace($loginUrl)) {
            throw "Could not parse one-time login URL from container output: $($loginRes.Lines -join ' ')"
        }

        if ($loginUrl -match '^http://127\.0\.0\.1:([0-9]+)/') {
            $activePort = $Matches[1]
        }

        Write-Host ""
        Write-Info "My Helper is ready!"
        Write-Host "  One-time login URL (valid 10 minutes, single use):"
        Write-Host "  $loginUrl"
        Write-Host ""

        if (-not $skipOpen) {
            if (-not [string]::IsNullOrWhiteSpace($env:SSH_CONNECTION) -or -not [string]::IsNullOrWhiteSpace($env:SSH_TTY)) {
                Write-Info "Remote SSH session detected. Forward the port locally before opening the URL:"
                Write-Host "  ssh -N -L 127.0.0.1:${activePort}:127.0.0.1:${activePort} <your-server>"
            }
            else {
                try {
                    Start-Process $loginUrl | Out-Null
                    Write-Info "Opened login URL in your default browser."
                }
                catch {
                    Write-WarnLine "Could not launch browser automatically; open the URL above manually."
                }
            }
        }

        Write-Host ""
        Write-Info "Quick management (install dir: $installDir):"
        Write-Host "  Upgrade / new login URL: re-run the same one-line command (keeps your data and keys)"
        Write-Host "  Stop service:            Set-Location `"$installDir`"; docker compose stop"
        Write-Host "  Reminder:                never run 'docker compose down -v' (-v permanently deletes your volume)"
    }
    finally {
        if ($null -eq $prevEnvPort) {
            Remove-Item Env:MY_HELPER_PORT -ErrorAction SilentlyContinue
        }
        else {
            $env:MY_HELPER_PORT = $prevEnvPort
        }
        Pop-Location
    }
} @PSBoundParameters
