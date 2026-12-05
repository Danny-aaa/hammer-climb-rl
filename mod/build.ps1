# 編譯 mod\<專案>\*.cs 成 HammerClimb<專案>.dll，並（選擇性）複製到遊戲的 BepInEx\plugins
# 用法：.\mod\build.ps1 -Project probe|bench [-GameDir "..."] [-Install]
# 編譯器用 Windows 內建的 .NET Framework csc.exe（C# 5），不需另外安裝 SDK。
# 參考的遊戲 DLL 直接從你自己的遊戲資料夾讀，不會被複製進 repo。
param(
    [Parameter(Mandatory = $true)][string]$Project,
    [string]$GameDir = "G:\SteamLibrary\steamapps\common\Getting Over It",
    [switch]$Install
)
$ErrorActionPreference = "Stop"
$csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$managed = Join-Path $GameDir "GettingOverIt_Data\Managed"
$core = Join-Path $GameDir "BepInEx\core"
$src = Join-Path $PSScriptRoot $Project
$out = Join-Path $src "bin"
$name = "HammerClimb" + (Get-Culture).TextInfo.ToTitleCase($Project)
New-Item -ItemType Directory -Force $out | Out-Null

$refs = @(
    "$core\BepInEx.dll", "$core\0Harmony.dll",
    "$managed\Assembly-CSharp.dll", "$managed\Rewired_Core.dll",
    "$managed\UnityEngine.dll", "$managed\UnityEngine.CoreModule.dll",
    "$managed\UnityEngine.Physics2DModule.dll", "$managed\UnityEngine.AudioModule.dll",
    "$managed\UnityEngine.ScreenCaptureModule.dll", "$managed\UnityEngine.IMGUIModule.dll",
    "$managed\UnityEngine.UI.dll", "$managed\UnityEngine.UIModule.dll", "$managed\Unity.TextMeshPro.dll",
    "$managed\netstandard.dll"
) | ForEach-Object { "/reference:$_" }

$files = @(Get-ChildItem $src -Filter *.cs | ForEach-Object { $_.FullName })
& $csc /nologo /codepage:65001 /target:library /optimize+ /nowarn:1701,1702 "/out:$out\$name.dll" @refs @files
if ($LASTEXITCODE -ne 0) { throw "編譯失敗" }
Write-Host "編譯完成：$out\$name.dll"

if ($Install) {
    $plugins = Join-Path $GameDir "BepInEx\plugins"
    New-Item -ItemType Directory -Force $plugins | Out-Null
    Copy-Item "$out\$name.dll" $plugins -Force
    Write-Host "已複製到 $plugins"
}
