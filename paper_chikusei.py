from pathlib import Path
import os, sys, runpy

root=Path(__file__).resolve().parent
os.chdir(root)
sys.path[:0]=[str(root/key) for key in ('pipeline','support','support/hsi_research_v2')]
runpy.run_path('pipeline/psprd_p119_p46_independent_n64.py',run_name='__main__')
