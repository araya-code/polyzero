@echo off
rem D43(4) idle re-time (13 Dec 07:47 idle window, Unity closed): Windows CPU-16, GPU hidden, clocks lifted, same builder
rem as the reference. Props = union of top 6 by stage-E s, top 6 by final() s, and t1+2 wall > 400 s in the (not idle)
rem overnight reference run. Programs must also equal the reference byte for byte (determinism check).
cd /d C:\Users\Arjun\polyzero
set CUDA_VISIBLE_DEVICES=-1
set HIP_VISIBLE_DEVICES=-1
set OMP_NUM_THREADS=16
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set PYTHONPATH=C:\Users\Arjun\polyzero
.venv-rocm\Scripts\python.exe out\d43\enum_time.py --out out/d43/cpu_idle --set m1v2 --seeds 0 --threads 16 12_satellite_dish 43_burger 09_four_poster_bed 19_space_fighter 02_horned_helmet 21_oak_tree 03_armour_stand 44_tiered_cake 28_market_stall 26_windmill 15_quad_drone 34_candelabra 07_cauldron_tripod >> out\d43\cpu_idle.log 2>&1
echo IDLEDONE >> out\d43\cpu_lifted_status.txt
