"""Offline reproduction from an extracted research supplement. Use a new output folder."""
import argparse
import csv
import json
import os
from pathlib import Path
import runpy
import shutil
import sys

STUDIES = ('A','B','C','D','C_noOpus','C_noSingle','A_alt','B_alt','C_alt','D_alt')

def read_plan(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def jobs(work):
    import refsim
    plan = read_plan(work/'specs/run_plan.csv')
    one = read_plan(work/'specs/run_plan_isolated.csv')
    multi = []
    for s in 'ABCD':
        for row in plan:
            tag = row['run']
            target = work/'generated_models'/tag/('sys'+s+'.py')
            multi.append((str(target),s,'base' if row['arm']=='base' else 'arm',tag))
        for reading in refsim.READINGS[s]:
            tag = 'ref_'+refsim.reading_name(s,reading)
            multi.append(('ref:'+s+':'+json.dumps(reading),s,'base',tag))
    iso = [(r['run'],r['system'],shared) for shared in (False,True) for r in one]
    if len(multi)!=334 or len(iso)!=336:
        raise ValueError('Unexpected experiment design')
    for target,s,_,tag in multi:
        if not tag.startswith('ref_') and not Path(target).is_file():
            raise FileNotFoundError(target)
    for tag,s,_ in iso:
        if not (work/'generated_models_isolated'/tag/('sys'+s+'.py')).is_file():
            raise FileNotFoundError(tag)
    return multi,iso

def simulate(work):
    import batch, batch_isolated, truth, truth_alt
    multi,iso=jobs(work)
    for shared in (False,True):
        for tag,s,status in batch.run_many(multi,workers=2,common=shared):
            if status!='ok':
                raise RuntimeError((tag,s,status))
    for tag,s,shared in iso:
        if batch_isolated.run_one(tag,s,shared)[-1]!='ok':
            raise RuntimeError((tag,s,shared))
    for s in 'ABCD':
        truth.truth_job(s)
        truth_alt.main(s)
    # Refresh the moments used for Table 6, budget and decision calculations.
    # Retain the historical classifier column solely for the original audit comparison.
    import numpy as np
    import pandas as pd
    out=work/'outputs'
    nom=pd.read_csv(out/'nominal_all_arms.csv')
    for i,r in nom.iterrows():
        x=json.loads((out/'runs'/f'{r.run}_{r.system}.json').read_text(encoding='utf8'))
        y=np.asarray(x['runs']['nominal'])
        for j in (1,2):
            sd=y[:,j-1].std(ddof=1)
            nom.loc[i,[f'm{j}',f'sd{j}',f'se{j}']]=[y[:,j-1].mean(),sd,sd/np.sqrt(len(y))]
    nom.to_csv(out/'nominal_all_arms.csv',index=False)
    iso_frame=pd.read_csv(out/'nominal_isolated.csv')
    for i,r in iso_frame.iterrows():
        rec=json.loads((out/'runs_isolated'/f'{r.run}_{r.system}.json').read_text(encoding='utf8'))
        y=np.asarray(rec['runs']['nominal'])
        for j in (1,2):
            sd=y[:,j-1].std(ddof=1)
            iso_frame.loc[i,[f'm{j}',f'sd{j}',f'se{j}']]=[y[:,j-1].mean(),sd,sd/np.sqrt(len(y))]
    iso_frame.to_csv(out/'nominal_isolated.csv',index=False)
    ref=pd.read_csv(out/'reference_readings_nominal.csv')
    for i,r in ref.iterrows():
        x=json.loads((out/'runs'/f'ref_{r.reading}_{r.system}.json').read_text(encoding='utf8'))['runs']
        y=np.asarray(x['nominal'])
        for j in (1,2):
            ref.loc[i,[f'kpi{j}',f'kpi{j}_se']]=[y[:,j-1].mean(),y[:,j-1].std(ddof=1)/np.sqrt(len(y))]
        ref.loc[i,'whatif1']=np.mean(x['whatif'],axis=0)[0]
    ref.to_csv(out/'reference_readings_nominal.csv',index=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['render','audit','analysis','simulate','plan'])
    parser.add_argument('data',type=Path)
    parser.add_argument('work',type=Path)
    parser.add_argument('--reps',type=int,default=1000,choices=range(1,1001),metavar='1..1000')
    parser.add_argument('--check',choices=['diagonal','full'],default='diagonal')
    arg=parser.parse_args()
    data=arg.data.resolve()
    work=arg.work.resolve()
    if data==work or data in work.parents:
        parser.error('Use a new folder outside the source data')
    if not (data/'specs/run_plan.csv').exists():
        parser.error('Provide the extracted replication directory')
    if arg.mode in ('render','audit','plan') and (arg.check!='diagonal' or arg.reps!=1000):
        parser.error('Archived coverage requires the original settings')
    for name in ('FIG_DIR','TABLES_DIR','DATASETS'):
        os.environ.pop(name,None)
    os.environ['SMA_CHECK']=arg.check
    work.mkdir(parents=True,exist_ok=False)
    code=work/'code'
    code.mkdir()
    for f in Path(__file__).resolve().with_name('code').glob('*.py'):
        shutil.copyfile(f,code/f.name)
    sys.path.insert(0,str(code))
    def run(name,*args):
        sys.argv=[str(code/(name+'.py')),*map(str,args)]
        print(name,*args,flush=True)
        runpy.run_path(sys.argv[0],run_name='__main__')
    shutil.copytree(data/'specs',work/'specs')
    if arg.mode in ('simulate','plan'):
        for folder in ('generated_models','generated_models_isolated'):
            shutil.copytree(data/folder,work/folder)
        if arg.mode=='plan':
            multi,iso=jobs(work)
            print('Planned records:',2*len(multi)+len(iso))
            return
    out=work/'outputs'
    out.mkdir()
    if arg.mode=='render':
        for f in (data/'outputs').glob('*.csv'):
            shutil.copyfile(f,out/f.name)
        shutil.copytree(data/'outputs/audit',out/'audit')
        # Figure 2 uses the four reference means from the archived truth pools.
        (out/'truth').mkdir()
        for system in 'ABCD':
            name=f'truth_{system}.npz'
            shutil.copyfile(data/'outputs/truth'/name,out/'truth'/name)
    else:
        for f in ['generation_log','generation_summary','nominal_isolated','nominal_all_arms','base_models_census',
                  'reference_readings_nominal','coverage_summary','coverage_summary_dayslik']:
            shutil.copyfile(data/'outputs'/(f+'.csv'),out/(f+'.csv'))
        shutil.copytree(data/'audit/out',work/'audit/out')
        shutil.copyfile(data/'audit/key.csv',work/'audit/key.csv')
        if arg.mode=='simulate':
            simulate(work)
        else:
            for folder in ('runs','runs_common','runs_isolated','runs_isolated_common','truth','truth_alt'):
                shutil.copytree(data/'outputs'/folder,out/folder)
        for stage in ('audit','fingerprints','decomposition','isolated','attribution','metamodel_check'):
            run('rev_'+stage)
        if arg.mode=='audit':
            shutil.copytree(data/'outputs/coverage_v2',out/'coverage_v2')
        else:
            for name in STUDIES:
                run('rev_coverage',name,arg.reps)
        run('rev_coverage_summary')
    run('rev_tables')
    run('rev_figures')
    if len(list((out/'tables').glob('*.tex')))!=18 or len(list((work/'figures').glob('*.png')))!=5:
        raise RuntimeError('Incomplete artifacts')
    (work/'settings.json').write_text(json.dumps(vars(arg) | {'data':data.name,'work':work.name},indent=2),encoding='utf8')

if __name__=='__main__':
    main()
