"""Executa o notebook consolidado; resultados locais podem conter dados restritos."""
import argparse
import sys
from jupyter_client import KernelManager
from pathlib import Path
import nbformat
from nbclient import NotebookClient

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError('Saída existente')
    root=Path(__file__).resolve().parents[1]
    nb=nbformat.read(root/'notebooks/analise_exploratoria.ipynb',as_version=4)
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    try:
        NotebookClient(nb,km=manager,timeout=300,resources={'metadata':{'path':str(root)}}).execute()
    finally:
        if manager.has_kernel: manager.shutdown_kernel(now=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    nbformat.write(nb,a.out)

if __name__=='__main__':main()
