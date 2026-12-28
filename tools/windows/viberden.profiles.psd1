# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# Composable Windows run profiles consumed by `tools/windows/viberden.ps1 run -Profile ...`.
# Multiple profiles may be combined with commas (e.g. `base,guestdbg`, `medio,renderdoc`).
@{
    play = @{
        Description  = 'Normal play: periodic stats off (critical errors still emitted)'
        StatsTokens  = @('off')
        PolicyTokens = @()
        Env          = @{}
    }
    base = @{
        Description  = 'Benchmark baseline: basic stats (benchmark_valid=true)'
        StatsTokens  = @('basic')
        PolicyTokens = @()
        Env          = @{}
    }
    medio = @{
        Description  = 'Medium stats: performance, work queues, health, and shaders (benchmark_valid=true)'
        StatsTokens  = @('medium')
        PolicyTokens = @()
        Env          = @{}
    }
    'medio-perf' = @{
        Description  = 'Medium stats plus fine-grained GPU puller/worker timing breakdown (benchmark_valid=false)'
        StatsTokens  = @('medium', 'perf')
        PolicyTokens = @()
        Env          = @{}
    }
    fast = @{
        Description  = '--perf-preset fast: what games run with by default, for a CLI run without saved settings'
        StatsTokens  = @()
        PolicyTokens = @()
        PerfPreset   = 'fast'
        Env          = @{}
    }
    full = @{
        Description  = 'Full diagnostic stats (benchmark_valid=false)'
        StatsTokens  = @('full')
        PolicyTokens = @()
        Env          = @{}
    }
    verify = @{
        Description  = 'Runtime verification oracle (benchmark_valid=false)'
        StatsTokens  = @('verify')
        PolicyTokens = @('gpu_threading=verify', 'read_trap=verify')
        Env          = @{}
    }
    resident = @{
        Description  = 'GPU Residency: keep eligible textures and render surfaces resident on device (gpu_residency=resident)'
        StatsTokens  = @()
        PolicyTokens = @('gpu_residency=resident')
        Env          = @{}
    }
    'resident-verify' = @{
        Description  = 'GPU Residency verification oracle against exact reference (gpu_residency=verify, benchmark_valid=false)'
        StatsTokens  = @('verify')
        PolicyTokens = @('gpu_residency=verify')
        Env          = @{}
    }
    renderdoc = @{
        Description  = 'Enable RenderDoc Vulkan capture layer'
        StatsTokens  = @()
        PolicyTokens = @()
        Env          = @{
            'ENABLE_VULKAN_RENDERDOC_CAPTURE' = '1'
        }
    }
    guestdbg = @{
        Description  = 'Forward guest debug logs with per-line flushing'
        StatsTokens  = @('guest_debug', 'flush_line')
        PolicyTokens = @()
        Env          = @{}
    }
    vkval = @{
        Description  = 'Enable VK_LAYER_KHRONOS_validation (benchmark_valid=false)'
        StatsTokens  = @('vk_validation')
        PolicyTokens = @()
        Env          = @{}
    }
}
