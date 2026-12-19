<#
.SYNOPSIS
在当前 Windows 上自动编译 openwhispr-stt-proxy 并注册/更新开机自启计划任务（无需管理员权限）。

.DESCRIPTION
使用当前用户的 Windows 任务计划程序（Task Scheduler）在用户登录时静默后台启动 openwhispr-stt-proxy.exe。
默认使用 -ldflags "-H=windowsgui" 编译以彻底避免弹出黑色控制台窗口，并通过 -log-file 将日志写入本地文件。

.PARAMETER NoBuild
跳过 go build，直接使用已有 openwhispr-stt-proxy.exe 二进制文件。

.PARAMETER Uninstall
停止运行中的服务并删除开机自启计划任务。

.PARAMETER DryRun
仅打印将要注册的计划任务配置与路径，不实际修改系统。

.PARAMETER Console
编译为普通控制台二进制（不传 -H=windowsgui），仅在需要终端前台调试时使用。

.PARAMETER TaskName
计划任务名称，默认 OpenWhisprSttProxy。

.PARAMETER LogPath
日志文件路径，默认 %LOCALAPPDATA%\openwhispr-stt-proxy\openwhispr-stt-proxy.log。

.PARAMETER Help
显示帮助信息。
#>
[CmdletBinding()]
param(
    [switch]$NoBuild,
    [switch]$Uninstall,
    [switch]$DryRun,
    [switch]$Console,
    [ValidateNotNullOrEmpty()]
    [string]$TaskName = 'OpenWhisprSttProxy',
    [string]$LogPath = '',
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Show-Usage {
    @'
Usage: pwsh .\install-windows.ps1 [options]

在当前 Windows 上自动编译 openwhispr-stt-proxy 并安装/更新任务计划程序开机自启配置（无需管理员权限）。

Options:
  -NoBuild            跳过 go build，直接使用已有 openwhispr-stt-proxy.exe
  -Uninstall          停止服务并移除开机自启计划任务
  -DryRun             仅打印将要注册的任务配置与路径，不实际修改系统
  -Console            编译为普通控制台程序（默认使用 -H=windowsgui 静默无黑窗运行）
  -TaskName <name>    自定义计划任务名称（默认 OpenWhisprSttProxy）
  -LogPath <path>     自定义日志文件路径（默认 %LOCALAPPDATA%\openwhispr-stt-proxy\openwhispr-stt-proxy.log）
  -Help               显示帮助信息
'@ | Write-Host
}

if ($Help) {
    Show-Usage
    return
}

$runningOnWindows = ($env:OS -eq 'Windows_NT') -or (
    [System.Environment]::OSVersion.Platform -eq [System.PlatformID]::Win32NT
)
if (-not $runningOnWindows) {
    throw '错误：此脚本仅适用于 Windows（任务计划程序）。macOS 请使用 ./install-launchd.sh。'
}

$ScriptDir = if (-not [string]::IsNullOrWhiteSpace($PSScriptRoot)) {
    $PSScriptRoot
} else {
    Split-Path -Parent $MyInvocation.MyCommand.Path
}
$BinPath = Join-Path $ScriptDir 'openwhispr-stt-proxy.exe'

if ([string]::IsNullOrWhiteSpace($LogPath)) {
    $baseLogDir = if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        Join-Path $env:LOCALAPPDATA 'openwhispr-stt-proxy'
    } else {
        Join-Path $ScriptDir 'logs'
    }
    $LogPath = Join-Path $baseLogDir 'openwhispr-stt-proxy.log'
} else {
    if (-not [System.IO.Path]::IsPathRooted($LogPath)) {
        $LogPath = Join-Path $PWD.Path $LogPath
    }
    $LogPath = [System.IO.Path]::GetFullPath($LogPath)
}

$LogDir = Split-Path -Parent $LogPath
$CurrentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$TaskArgs = "-log-file `"$LogPath`""

function Stop-ProxyService {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name,
        [Parameter(Mandatory = $true)]
        [string]$ExecutablePath
    )

    $existingTask = Get-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
    if ($null -ne $existingTask) {
        try {
            Stop-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
        } catch {
            # 任务未处于运行状态时忽略
        }
    }

    $normalizedTarget = $ExecutablePath
    try {
        if (Test-Path -LiteralPath $ExecutablePath) {
            $normalizedTarget = (Resolve-Path -LiteralPath $ExecutablePath).Path
        }
    } catch {
        $normalizedTarget = $ExecutablePath
    }

    $procName = [System.IO.Path]::GetFileNameWithoutExtension($ExecutablePath)
    $deadline = (Get-Date).AddSeconds(5)
    do {
        $matching = @()
        foreach ($proc in @(Get-Process -Name $procName -ErrorAction SilentlyContinue)) {
            if ($null -eq $proc) {
                continue
            }
            try {
                $procPath = $proc.Path
                if (-not [string]::IsNullOrWhiteSpace($procPath) -and
                    [string]::Equals($procPath, $normalizedTarget, [System.StringComparison]::OrdinalIgnoreCase)) {
                    $matching += $proc
                }
            } catch {
                # 无法读取其他用户或受保护进程路径时跳过
            }
        }

        if ($matching.Count -eq 0) {
            break
        }

        foreach ($proc in $matching) {
            try {
                Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            } catch {
            }
        }
        Start-Sleep -Milliseconds 250
    } while ((Get-Date) -lt $deadline)
}

if ($Uninstall) {
    if ($DryRun) {
        Write-Host "[dry-run] 将停止进程并删除计划任务：$TaskName（目标程序：$BinPath）"
        return
    }

    Write-Host "正在停止并卸载计划任务 $TaskName ..."
    Stop-ProxyService -Name $TaskName -ExecutablePath $BinPath

    $existingTask = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($null -ne $existingTask) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "已删除计划任务：$TaskName"
    } else {
        Write-Host "未找到计划任务 $TaskName，无需删除。"
    }
    Write-Host '卸载完成。'
    return
}

if ($DryRun) {
    $buildMode = if ($NoBuild) {
        'skip (-NoBuild)'
    } elseif ($Console) {
        'go build -o openwhispr-stt-proxy.exe . (console)'
    } else {
        'go build -ldflags -H=windowsgui -o openwhispr-stt-proxy.exe . (headless GUI subsystem)'
    }

    Write-Host "# Task name:         $TaskName"
    Write-Host "# Run as user:       $CurrentUser (Interactive, RunLevel=Limited)"
    Write-Host "# Trigger:           AtLogOn ($CurrentUser)"
    Write-Host "# Binary path:       $BinPath"
    Write-Host "# Build command:     $buildMode"
    Write-Host "# Arguments:         $TaskArgs"
    Write-Host "# Working directory: $ScriptDir"
    Write-Host "# Log path:          $LogPath"
    Write-Host '# Settings:          AllowStartIfOnBatteries, DontStopIfGoingOnBatteries, ExecutionTimeLimit=Unlimited, MultipleInstances=IgnoreNew, RestartOnFailure=3x/1m'
    return
}

# 1. 先停止已有服务进程，避免 Windows 下占用 exe 文件导致 go build 覆盖失败
Stop-ProxyService -Name $TaskName -ExecutablePath $BinPath

# 2. 编译二进制
if (-not $NoBuild) {
    $goCmd = Get-Command go -ErrorAction SilentlyContinue
    if ($null -eq $goCmd) {
        throw '错误：未找到 go 命令。请先安装 Go (1.24+) 或传入 -NoBuild 使用已有二进制文件。'
    }

    $buildArgs = @('build')
    if (-not $Console) {
        $buildArgs += @('-ldflags', '-H=windowsgui')
    }
    $buildArgs += @('-o', $BinPath, '.')

    Write-Host "正在编译 $BinPath ..."
    Push-Location -LiteralPath $ScriptDir
    try {
        & $goCmd.Source @buildArgs
        if ($LASTEXITCODE -ne 0) {
            throw "错误：go build 失败（退出码：$LASTEXITCODE）。"
        }
    } finally {
        Pop-Location
    }
}

if (-not (Test-Path -LiteralPath $BinPath)) {
    throw "错误：找不到可执行文件 $BinPath。"
}

# 3. 如果 .env 不存在，则从 .env.example 初始化一份
$envPath = Join-Path $ScriptDir '.env'
$envExamplePath = Join-Path $ScriptDir '.env.example'
$envCreated = $false
if (-not (Test-Path -LiteralPath $envPath) -and (Test-Path -LiteralPath $envExamplePath)) {
    Copy-Item -LiteralPath $envExamplePath -Destination $envPath
    $envCreated = $true
}

# 4. 确保日志目录存在
if (-not [string]::IsNullOrWhiteSpace($LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

# 5. 注册/更新当前用户的登录自启计划任务（无需管理员权限）
$action = New-ScheduledTaskAction `
    -Execute $BinPath `
    -Argument $TaskArgs `
    -WorkingDirectory $ScriptDir

$trigger = New-ScheduledTaskTrigger -AtLogOn -User $CurrentUser

$principal = New-ScheduledTaskPrincipal `
    -UserId $CurrentUser `
    -LogonType Interactive `
    -RunLevel Limited

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Principal $principal `
    -Settings $settings `
    -Description 'OpenWhispr local STT proxy (openwhispr-stt-proxy)' `
    -Force | Out-Null

Write-Host "已注册计划任务：$TaskName（登录用户：$CurrentUser）"

# 6. 立即启动任务并确认状态
Start-ScheduledTask -TaskName $TaskName

$started = $false
for ($i = 0; $i -lt 12; $i++) {
    Start-Sleep -Milliseconds 250
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($null -ne $task -and $task.State -eq 'Running') {
        $started = $true
        break
    }
}

if ($started) {
    Write-Host "已启动计划任务：$TaskName"
} else {
    Write-Warning "计划任务 $TaskName 已触发，但当前未检测到 Running 状态，请检查日志：$LogPath"
}
Write-Host "日志文件：$LogPath"

if ($envCreated) {
    Write-Host ''
    Write-Host "提示：已自动创建 $envPath，请填入 ELEVENLABS_API_KEY / OPENROUTER_API_KEY（保存后会自动热加载，无需重启）。"
}

Write-Host ''
Write-Host '常用运维命令：'
Write-Host "  查看状态：Get-ScheduledTask -TaskName '$TaskName' | Select-Object TaskName, State"
Write-Host "  重启服务：Stop-ScheduledTask -TaskName '$TaskName'; Start-ScheduledTask -TaskName '$TaskName'"
Write-Host "  查看日志：Get-Content -Path '$LogPath' -Tail 50 -Wait"
Write-Host '  卸载自启：pwsh .\install-windows.ps1 -Uninstall'
