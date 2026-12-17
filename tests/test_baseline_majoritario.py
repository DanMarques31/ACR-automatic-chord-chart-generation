import sys
from pathlib import Path
import pandas as pd
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from avaliar_baseline_majoritario import select_majority
from acr.evaluation import EvaluationConfig, evaluate_intervals, aggregate_cross_validation


def test_selection_uses_only_train_duration_and_resolves_ties():
    rows = [(0,'train','baseline25','C:maj',10,1), (0,'train','baseline25','G:maj',9,200),
            (0,'test','baseline25','G:maj',5000,900), (1,'train','baseline25','G:maj',7000,10),
            (0,'train','quality169','N',9000,1)]
    df = pd.DataFrame(rows, columns=['fold','particao','projecao','classe','duracao_elegivel_s','eventos'])
    assert select_majority(df,0,'baseline25') == ('C:maj',10.,19.)
    df.loc[1,'duracao_elegivel_s'] = 10
    assert select_majority(df,0,'baseline25')[0] == 'C:maj'
    assert select_majority(df,0,'quality169')[0] == 'N'


def test_masks_n_and_own_common_projection():
    ref=[{'start_time':0,'end_time':2,'chord_str':'N'},
         {'start_time':2,'end_time':5,'chord_str':'C:7'},
         {'start_time':5,'end_time':7,'chord_str':'X'}]
    n=[{'start_time':0,'end_time':7,'chord_str':'N'}]
    own=evaluate_intervals(ref,n,7,recording_id='a',config=EvaluationConfig('quality169','exact'))
    assert abs(own['evaluated_duration_s'] - 5) < 1e-9
    assert abs(own['correct_duration_s'] - 2) < 1e-9
    assert abs(own['wcsr'] - .4) < 1e-9
    c7=[{'start_time':0,'end_time':7,'chord_str':'C:7'}]
    common=evaluate_intervals(ref,c7,7,recording_id='a',config=EvaluationConfig('baseline25','common169'))
    assert abs(common['evaluated_duration_s'] - 5) < 1e-9
    assert abs(common['correct_duration_s'] - 3) < 1e-9


def test_five_fold_aggregation_weighted_by_duration():
    rows=[]
    for fold in range(5):
        duration=fold+1
        ref=[{'start_time':0,'end_time':duration,'chord_str':'C:maj'}]
        pred=[{'start_time':0,'end_time':duration,'chord_str':'C:maj' if fold==0 else 'G:maj'}]
        from acr.evaluation import EvaluationContext
        ctx=EvaluationContext(partition_scheme='synthetic',fold_id=str(fold),split='test')
        rows.append(evaluate_intervals(ref,pred,duration,recording_id=str(fold),context=ctx))
    result=aggregate_cross_validation(rows)['out_of_fold']
    assert abs(result['micro']['wcsr'] - 1/15) < 1e-9
    assert abs(result['macro']['wcsr'] - 1/5) < 1e-9


def suite():
    return unittest.TestSuite(unittest.FunctionTestCase(f) for f in (
        test_selection_uses_only_train_duration_and_resolves_ties,
        test_masks_n_and_own_common_projection,
        test_five_fold_aggregation_weighted_by_duration))


if __name__ == '__main__':
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite()).wasSuccessful())


def load_tests(loader, tests, pattern):
    return suite()
