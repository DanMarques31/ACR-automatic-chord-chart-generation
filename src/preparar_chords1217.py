import argparse,os
from pathlib import Path
from acr.dataset import build_manifest

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['manifest'])
    p.add_argument('--dataset-dir',type=Path,default=Path(os.environ.get('CHORDS1217_DIR','datasets/chords1217')))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--quarantine',type=Path,default=Path('configs/quarentena-chords1217.json'))
    a=p.parse_args();build_manifest(a.dataset_dir,a.out,a.quarantine)

if __name__=='__main__':main()
