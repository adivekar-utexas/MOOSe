<#
.SYNOPSIS
  EmoPrompt on WildGuard: Jev task LLM, DeepSeek optimizer, 4 steps, then
  per-step Pareto-front evaluation and final pareto-front.yaml evaluation.

.DESCRIPTION
  1. promptmoo train  (all run settings below are hardcoded CLI overrides)
  2. expt\eval_emoprompt_steps.py
       - reads pareto_fronts\pareto_front_<0..4>.parquet, collects the
         surviving rank-0 prompt IDs per step -> step_prompt_ids.json
       - evaluates every unique ID individually on the same test sample
       - evaluates "final_front" = final pareto-front.yaml ensemble + each member
       - writes step_evaluation_summary.csv / step_evaluation_results.json
  3. Prints a per-step table (mean / max accuracy across front members).

.EXAMPLE
  .\expt\run_emoprompt_wildguard_jev.ps1
  .\expt\run_emoprompt_wildguard_jev.ps1 -SkipTrain -OutputDir outputs\emoprompt_wildguard_jev_20261123_233000
#>
param(
    [string]$OutputDir = "",
    [switch]$SkipTrain,
    [switch]$MapOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python    = Join-Path $Root ".venv\Scripts\python.exe"
$PromptMoo = Join-Path $Root ".venv\Scripts\promptmoo.exe"
$Config    = Join-Path $Root "configs\algo\emoprompt_params.yaml"

# ---- Hardcoded run settings ----
$Steps                 = 4
$BatchSize             = 32
$NumCandidates         = 3
$PopulationSize        = 6
$PMutate               = "0.5"    # 1 - PMutate = combine probability
$EvalSize              = "null"   # full configured WildGuard test split

$TaskModel             = "openrouter/~typesafe/jev-latest"
$TaskKeyEnv            = "OPENROUTER_API_KEY"

$OptimizerModel        = "openai/deepseek-v4.1-flash-max"
$OptimizerKeyEnv       = "AG0"
$OptimizerApiBase      = "https://adivekar-server.tailfcaae5.ts.net/1c32-018b-e83f/v1"
$OptimizerTemperature  = "1.0"

if ($OutputDir -eq "") {
    $OutputDir = "outputs\emoprompt_wildguard_jev_" + (Get-Date -Format "yyyyMMdd_HHmmss")
}
$OutputDir = [System.IO.Path]::GetFullPath((Join-Path $Root $OutputDir))
$RunName   = Split-Path -Leaf $OutputDir

foreach ($exe in @($Python, $PromptMoo)) {
    if (-not (Test-Path $exe)) { throw "Missing executable: $exe" }
}

if (-not $SkipTrain) {
    foreach ($name in @($TaskKeyEnv, $OptimizerKeyEnv)) {
        if (-not [Environment]::GetEnvironmentVariable($name)) {
            throw "Environment variable $name is not set."
        }
    }

    Write-Host "=== Training EmoPrompt -> $OutputDir ===" -ForegroundColor Cyan
    & $PromptMoo train $Config `
        --train.steps $Steps `
        --train.batch-size $BatchSize `
        --no-train.use-fixed-training-batch `
        --train.num-candidates $NumCandidates `
        --train.population-size $PopulationSize `
        --train.p-mutate $PMutate `
        --train.task-llm.name $TaskModel `
        --train.task-llm.api-key-name $TaskKeyEnv `
        --train.task-llm.api-base null `
        --train.optimizer-llm.name $OptimizerModel `
        --train.optimizer-llm.api-key-name $OptimizerKeyEnv `
        --train.optimizer-llm.api-base $OptimizerApiBase `
        --train.optimizer-llm.temperature $OptimizerTemperature `
        --run.name $RunName `
        --run.output-dir $OutputDir
    if ($LASTEXITCODE -ne 0) { throw "promptmoo train failed (exit $LASTEXITCODE)" }
}

Write-Host "=== Evaluating per-step Pareto fronts + final pareto-front.yaml ===" -ForegroundColor Cyan
$evalArgs = @("expt\eval_emoprompt_steps.py", $OutputDir, "--config", $Config,
              "--steps", $Steps, "--eval-size", $EvalSize)
if ($MapOnly) { $evalArgs += "--map-only" }
& $Python @evalArgs
if ($LASTEXITCODE -ne 0) { throw "eval_emoprompt_steps.py failed (exit $LASTEXITCODE)" }

if ($MapOnly) {
    Get-Content (Join-Path $OutputDir "step_prompt_ids.json")
    return
}

# ---- Per-step Pareto-front performance ----
$summary = Import-Csv (Join-Path $OutputDir "step_evaluation_summary.csv")
$metricCols = $summary[0].PSObject.Properties.Name | Where-Object { $_ -like "*_accuracy" }

Write-Host "`n=== Pareto-front performance per step (individual members) ===" -ForegroundColor Cyan
$summary | Where-Object { $_.selection -eq "historical_front_member" } |
    Group-Object step | Sort-Object { [int]$_.Name } | ForEach-Object {
        $row = [ordered]@{ step = [int]$_.Name; front_size = $_.Count }
        foreach ($col in $metricCols) {
            $vals = $_.Group | Where-Object { $_.$col -ne "" } | ForEach-Object { [double]$_.$col }
            if ($vals) {
                $m = $vals | Measure-Object -Average -Maximum
                $row["$col (mean)"] = [math]::Round($m.Average, 4)
                $row["$col (max)"]  = [math]::Round($m.Maximum, 4)
            }
        }
        [pscustomobject]$row
    } | Format-Table -AutoSize

Write-Host "=== Final pareto-front.yaml (ensemble + members) ===" -ForegroundColor Cyan
$summary | Where-Object { $_.selection -like "final_ensemble*" } |
    Select-Object (@("selection", "prompt_id") + $metricCols) | Format-Table -AutoSize

Write-Host "Results: $OutputDir\step_evaluation_summary.csv"
