"""Compile the portable C++ bootstrap acceleration libraries."""
import os,subprocess,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
cxx=os.environ.get('CXX') or shutil.which('c++') or shutil.which('g++')
if not cxx:raise SystemExit('Install a C++ compiler (g++ or clang++) first.')
for directory,source,target in [
 ('flash_van_field2','field_ess_kernels.cpp','field_ess_kernels.so'),
 ('flash_van/KCM_SCGF_demo','kcm_joint_statistics_20261011.cpp','kcm_joint_statistics_20261011.so'),
 ('flash_van_mpvan','wpe_statistics_20261013.cpp','wpe_statistics.so')]:
 p=ROOT/'experiments'/directory
 subprocess.run([cxx,'-O3','-std=c++17','-shared','-fPIC',str(p/source),'-o',str(p/target)],check=True)
 print(target)
