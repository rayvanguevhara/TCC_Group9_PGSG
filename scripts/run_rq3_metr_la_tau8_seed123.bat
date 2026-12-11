@echo off
setlocal
cd /d "%~dp0.."

if not exist "results\rq3" mkdir "results\rq3"

set "DATA_DIR=data\processed\METR-LA"
if exist "data\raw\adj_mx.pkl" (
    set "ADJ_PATH=data\raw\adj_mx.pkl"
) else (
    set "ADJ_PATH=adj_mx.pkl"
)
set "OUT_DIR=results\rq3"

echo ============================================================================
echo [RQ3 LOKAL RTX 3050] METR-LA ^| fixed ^| tau=8 ^| 6 Metode x seed 1-3 (18 run)
echo Diagnostik RQ1: MATI ^| AMP: ON ^| Resume: ON
echo ============================================================================

for %%S in (1 2 3) do (
    call :run_one pgsg_adam        %%S "--lambda_g1 0.4 --lambda_g2 0.05 --lambda_g3 0.1 --const_g1 1.0 --const_g2 1.0 --const_g3 1.0"
    if errorlevel 1 exit /b 1

    call :run_one global_exp_adam  %%S "--lambda_g1 0.109091 --lambda_g2 0.109091 --lambda_g3 0.109091 --const_g1 1.0 --const_g2 1.0 --const_g3 1.0"
    if errorlevel 1 exit /b 1

    call :run_one dasgd            %%S "--lambda_g1 0.0 --lambda_g2 0.0 --lambda_g3 0.0 --const_g1 1.0 --const_g2 1.0 --const_g3 1.0 --dasgd_w 5"
    if errorlevel 1 exit /b 1

    call :run_one async_const_mult %%S "--lambda_g1 0.2 --lambda_g2 0.2 --lambda_g3 0.2 --const_g1 0.548812 --const_g2 0.548812 --const_g3 0.548812"
    if errorlevel 1 exit /b 1

    call :run_one staleness_aware  %%S ""
    if errorlevel 1 exit /b 1

    call :run_one adam_ga          %%S ""
    if errorlevel 1 exit /b 1
)

echo.
echo ============================================================================
echo [SELESAI SEMUA] 18/18 run RQ3 METR-LA tau=8 (seed 1-3) tuntas!
echo ============================================================================
exit /b 0

:run_one
set "METHOD=%~1"
set "SEED=%~2"
set "EXTRA_ARGS=%~3"
set "RUN_ID=METR-LA__%METHOD%__fixed__tau8__seed%SEED%"

if exist "%OUT_DIR%\%RUN_ID%_summary.json" (
    echo [SKIP/DONE] %RUN_ID% sudah ada di %OUT_DIR%
    exit /b 0
)

echo.
echo === [RQ3 TAU=8] METR-LA ^| %METHOD% ^| seed=%SEED% ===
python -u scripts/run_sim.py --dataset METR-LA --data_dir "%DATA_DIR%" --adj_path "%ADJ_PATH%" --output_dir "%OUT_DIR%" --method %METHOD% --schedule fixed --tau 8 --seed %SEED% --epochs 100 --batch_size 64 %EXTRA_ARGS% --amp --resume --device cuda
if errorlevel 1 (
    echo [ERROR] Gagal pada %RUN_ID%
    exit /b 1
)
exit /b 0