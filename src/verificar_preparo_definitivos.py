"""Recalcula alvos de treino/validação e compara os arquivos já preparados."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from acr.definitive import verify_preparation, write_json, FoldWindows
from acr.dataset import sha256_file
from acr.labels import CLASSES_25, CLASSES_169
from preparar_experimentos_definitivos import create_targets


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prep',type=Path,required=True);p.add_argument('--manifests',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists(): raise FileExistsError('Saída já existe')
    root=Path('experimentos/saidas').resolve()
    if not args.out.resolve().is_relative_to(root): raise ValueError('Saída deve estar em experimentos/saidas')
    start=time.perf_counter();summary=[]
    for fold in range(5):
        rows,index,norm,complete=verify_preparation(args.manifests,args.prep,fold)
        for split,items in rows.items():
            for projection in ('baseline25','quality169'):
                dataset=FoldWindows(items,index,args.prep,fold,split,projection,norm,108,6)
                x,y,mask=dataset[0]
                if x.shape!=(144,120) or y.shape!=(120,) or mask.shape!=(120,):
                    raise ValueError('Janela com dimensões inválidas')
                dataset.close()
        count=0
        for split,items in rows.items():
            for row in items:
                ident=row['id'];times=np.load(Path(index[ident]['path'])/'times_s.npy',mmap_mode='r',allow_pickle=False)
                folder=args.prep/f'fold{fold}'/split/ident
                for projection,classes in (('baseline25',CLASSES_25),('quality169',CLASSES_169)):
                    target,mask=create_targets(row,times,projection,classes)
                    actual=np.load(folder/('target_'+projection+'.npy'),mmap_mode='r',allow_pickle=False)
                    valid=np.load(folder/('valid_'+projection+'.npy'),mmap_mode='r',allow_pickle=False)
                    if not np.array_equal(target,actual) or not np.array_equal(mask,valid):
                        raise ValueError('Alvo/máscara divergente')
                count+=1
        summary.append({'fold':fold,'recordings':count,'manifest_sha256':complete['manifest_sha256'],
                        'normalizer_sha256':complete['normalizer_sha256'],
                        'fold_preparation_sha256':sha256_file(args.prep/f'fold{fold}'/'complete.json')})
        print(f'VALIDADO fold={fold} gravacoes={count} elapsed={time.perf_counter()-start:.1f}s',flush=True)
    write_json(args.out,{'folds':summary,'elapsed_s':time.perf_counter()-start,
                        'verifier_sha256':sha256_file(Path(__file__)),
                        'preparer_sha256':sha256_file(Path('src/preparar_experimentos_definitivos.py')),
                        'projection_code_sha256':sha256_file(Path('src/acr/labels.py'))})


if __name__=='__main__':main()
