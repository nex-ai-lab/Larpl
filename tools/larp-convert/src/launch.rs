use std::{fs, path::Path};

use anyhow::{Context, Result};

use crate::{
    ShaderJob,
    manifest::CURRENT,
    pack,
};

fn quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

fn path_literal(path: &Path) -> Result<String> {
    let path = dunce::simplified(path);
    Ok(quote(
        path.to_str().context("launcher paths must be Unicode")?,
    ))
}

pub struct Options {
    pub textures: bool,
    pub nvtex2: bool,
    pub memory: bool,
    pub partial_sga_package: bool,
    pub direct_boot: bool,
}

pub fn write(
    root: &Path,
    game: &Path,
    original: &Path,
    shaders: Option<&ShaderJob>,
    options: Options,
) -> Result<()> {
    let Options { textures, nvtex2, memory, partial_sga_package, direct_boot } = options;
    let default_game = path_literal(game)?;
    let default_title = path_literal(original)?;
    let title_name = quote(
        original
            .file_name()
            .and_then(|name| name.to_str())
            .context("original title filename must be Unicode")?,
    );
    let sga_guard = if partial_sga_package {
        "throw 'This partial SGA package is for PE/HAL verification. Hosted launch requires the full 157-slot package.'\n"
    } else {
        ""
    };

    let mut ps = if direct_boot {
        format!(
            r#"param(
    [string]$GameDir = $env:LARP_GAME_DIR,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$TitleArgs
)
$ErrorActionPreference = 'Stop'
if (!$GameDir) {{ $GameDir = {default_game} }}
$GameDir = (Resolve-Path -LiteralPath $GameDir).ProviderPath
$NativeTitle = Join-Path $PSScriptRoot 'larp.exe'
"#
        )
    } else {
        format!(
        r#"param(
    [string]$GameDir = $env:LARP_GAME_DIR,
    [string]$TitleExe,
    [string]$Runtime,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$TitleArgs
)
$ErrorActionPreference = 'Stop'
{sga_guard}$overrideGameDir = [bool]$GameDir
if (!$GameDir) {{ $GameDir = {default_game} }}
if (!$TitleExe) {{
    if ($overrideGameDir) {{ $TitleExe = Join-Path $GameDir {title_name} }}
    else {{ $TitleExe = {default_title} }}
}}
if (!$Runtime) {{ $Runtime = Join-Path $PSScriptRoot 'bin\larp.exe' }}
if (!(Test-Path -LiteralPath $Runtime -PathType Leaf)) {{
    throw "Cannot find larp.exe at $Runtime. Place a compatible runtime in bin or pass -Runtime."
}}
if (!(Test-Path -LiteralPath $TitleExe -PathType Leaf)) {{
    throw "Cannot find the original title at $TitleExe. Pass -GameDir or -TitleExe."
}}
$Runtime = (Resolve-Path -LiteralPath $Runtime).ProviderPath
$TitleExe = (Resolve-Path -LiteralPath $TitleExe).ProviderPath
$GameDir = (Resolve-Path -LiteralPath $GameDir).ProviderPath
"#
        )
    };

    if let Some(job) = shaders {
        for (key, value) in &job.switches {
            ps.push_str(&format!(
                "[Environment]::SetEnvironmentVariable({}, {}, 'Process')\n",
                quote(key),
                quote(value)
            ));
        }
    }
    ps.push_str(if direct_boot {
        r#"
$env:LARP_GAME_DIR = $GameDir
$env:LARP_CACHE_DIR = Join-Path $PSScriptRoot 'cache'
$env:LARP_PREWARM_TIER = 'full'
"#
    } else {
        r#"
$env:LARP_GAME_DIR = $GameDir
$env:LARP_TITLE_EXE = Join-Path $PSScriptRoot 'larp.exe'
$env:LARP_HAL_DLL = Join-Path $PSScriptRoot 'larp_hal.dll'
if (!(Test-Path -LiteralPath $env:LARP_HAL_DLL -PathType Leaf)) {
    throw "Cannot find the staged HAL at $env:LARP_HAL_DLL."
}
$env:LARP_NVI_BOOT = '1'
$env:LARP_CACHE_DIR = Join-Path $PSScriptRoot 'cache'
$env:LARP_PREWARM_TIER = 'full'
"#
    });
    ps.push_str(if shaders.is_some() {
        "$env:LARP_SHADER_PACK_ONLY = '1'\n"
    } else {
        "$env:LARP_SHADER_PACK_ONLY = '0'\n"
    });
    if let Some(job) = shaders {
        if job.tune.is_some() {
            ps.push_str(
                "$env:LARP_SHADER_TUNE_JSON = Join-Path $PSScriptRoot 'shader_tune_table.json'\n",
            );
        } else {
            ps.push_str("Remove-Item Env:LARP_SHADER_TUNE_JSON -ErrorAction SilentlyContinue\n");
        }
    }
    if nvtex2 || memory {
        ps.push_str("$env:LARP_PC_DSTORAGE = '1'\n");
    } else {
        ps.push_str("Remove-Item Env:LARP_PC_DSTORAGE -ErrorAction SilentlyContinue\n");
    }
    if memory {
        let rel = pack::MEMORY_PACK.replace('/', "\\");
        ps.push_str(&format!("$env:LARP_NVDS_PACK = Join-Path $PSScriptRoot {}\n", quote(&rel)));
    }
    if textures {
        let rel = pack::TEXTURE_PACK.replace('/', "\\");
        ps.push_str(&format!("$env:LARP_NVTEX_PACK = Join-Path $PSScriptRoot {}\n$env:LARP_NVTEX_STORE = $env:LARP_NVTEX_PACK\n", quote(&rel)));
    }
    ps.push_str(if direct_boot {
        r#"
Push-Location -LiteralPath $PSScriptRoot
try {
    & $NativeTitle @TitleArgs | Out-Default
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
"#
    } else {
        r#"
# Optional switches for a compatible runtime. Enable these in the calling environment.
# LARP_EVICT_PIECES=trim
# LARP_GUT_UMA=1
# LARP_PTLAS=1
# LARP_SGA_RECORD=native (also STEP3, STEP4, STEP4B, STEP5 where supported)
# LARP_NVTEX_STORE=<path to an existing NVTEX1 store> for builds without a baked store.

Push-Location -LiteralPath $PSScriptRoot
try {
    if ($TitleArgs) { & $Runtime run $TitleExe --execute -- @TitleArgs }
    else { & $Runtime run $TitleExe --execute }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
"#
    });
    // Windows PowerShell 5.1 needs the BOM for Unicode paths and switches.
    fs::write(
        root.join(CURRENT.ps),
        format!("\u{feff}{}", ps.replace('\n', "\r\n")),
    )
    .context("writing PowerShell launcher")?;
    fs::write(root.join(CURRENT.cmd), concat!(
        "@echo off\r\n",
        "setlocal DisableDelayedExpansion\r\n",
        "\"%SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe\" -NoProfile -File \"%~dp0launch-larp.ps1\" %*\r\n",
        "exit /b %ERRORLEVEL%\r\n",
    )).context("writing command launcher")?;
    Ok(())
}
