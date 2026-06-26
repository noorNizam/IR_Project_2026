@echo off
set PYTHON=C:\Users\LENOVO\AppData\Local\Programs\Python\Python312\python.exe
set ROOT=C:\Users\LENOVO\Desktop\IR_Project
cd /d %ROOT%

echo === Step 1: R1 Benchmark ===
%PYTHON% scripts/benchmark_preprocessing.py --sample-size 10000 --output reports/preprocessing_10k.json
if %ERRORLEVEL% neq 0 (
    echo ERROR: R1 benchmark failed
    exit /b 1
)

echo === Step 2: R2 Benchmark ===
%PYTHON% scripts/benchmark_representation.py --sample-size 5000 --output reports/representation_5k.json
if %ERRORLEVEL% neq 0 (
    echo ERROR: R2 benchmark failed
    exit /b 1
)

echo === Step 3: Evaluation (BM25 only) ===
%PYTHON% scripts/evaluate_models.py --models bm25_default --max-features 50000 --output reports/evaluation_bm25.json
if %ERRORLEVEL% neq 0 (
    echo ERROR: Evaluation failed
    exit /b 1
)

echo === Step 4: Pytest ===
%PYTHON% -m pytest tests/ -v --tb=short --junitxml=reports/test_results.xml
if %ERRORLEVEL% neq 0 (
    echo ERROR: Tests failed
    exit /b 1
)

echo === Done ===
