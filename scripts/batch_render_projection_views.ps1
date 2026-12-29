# Render 6 fixed views (256x256, black background) for every ESB model.
#
#   powershell -ExecutionPolicy Bypass -File scripts\batch_render.ps1 `
#       -Esb "D:\pycharm\3D CAD\ESB" -Out projection_views `
#       -Blender "D:\blender\blender-2.79b-windows64\blender.exe"
#
# Each model becomes  <Out>/<class>/<class> <index>.<view 0..5>.png
# (index = 1-based position of the .STL in sorted filename order).
param(
    [string]$Esb = "D:\pycharm\3D CAD\ESB",
    [string]$Out = "projection_views",
    [string]$Blender = "D:\blender\blender-2.79b-windows64\blender.exe",
    [int]$Size = 256
)
$ErrorActionPreference = 'Continue'
$script  = Join-Path $PSScriptRoot "render_projection_views.py"
$Out     = (New-Item -ItemType Directory -Force $Out).FullName
$log     = Join-Path $Out "render_progress.csv"
"class,model,ok,seconds" | Set-Content $log -Encoding utf8

$done = 0
foreach ($cls in Get-ChildItem $Esb -Directory | Where-Object { $_.Name -ne 'Miscellaneous' } | Sort-Object Name) {
    $stls = Get-ChildItem $cls.FullName -Filter *.STL -File | Sort-Object Name
    $i = 0
    foreach ($stl in $stls) {
        $i++
        $prefix = "$($cls.Name) $i"
        $dir = Join-Path $Out $cls.Name
        New-Item -ItemType Directory -Force $dir | Out-Null
        if (Test-Path (Join-Path $dir "$prefix.5.png")) { continue }

        $env:RENDER_STL    = $stl.FullName
        $env:RENDER_OUT    = $dir
        $env:RENDER_PREFIX = $prefix
        $env:RENDER_SIZE   = "$Size"
        $env:RENDER_LOG    = (Join-Path $dir "$prefix.log")

        $t0 = Get-Date
        & $Blender -b -P $script *> $null
        $sec = [int]((Get-Date) - $t0).TotalSeconds
        $ok = Test-Path (Join-Path $dir "$prefix.5.png")
        Add-Content $log "$($cls.Name),$i,$ok,$sec"
        $done++
        if ($done % 50 -eq 0) { Write-Output "rendered $done" }
    }
}
Write-Output "ALL DONE: $done models -> $Out"
