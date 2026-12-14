@echo off
rem D43 cap measurement main run (advisor 13 Dec): Windows CPU-16, GPU hidden, clocks lifted, programs saved.
cd /d C:\Users\Arjun\polyzero
set CUDA_VISIBLE_DEVICES=-1
set HIP_VISIBLE_DEVICES=-1
set OMP_NUM_THREADS=16
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set PYTHONPATH=C:\Users\Arjun\polyzero
.venv-rocm\Scripts\python.exe out\d43\enum_time.py --out out/d43/cpu_lifted --set m1v2 --seeds 0 --threads 16 >> out\d43\cpu_lifted_m1v2.log 2>&1
.venv-rocm\Scripts\python.exe out\d43\enum_time.py --out out/d43/cpu_lifted_ex --set examples --seeds 0 1 2 --threads 16 >> out\d43\cpu_lifted_ex.log 2>&1
echo ALLDONE >> out\d43\cpu_lifted_status.txt
