import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('parallel_rollout',Path(__file__).resolve().parents[1]/'scripts'/'parallel_rollout.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

# A worker: --fail-seed exits mid-run, --crash-seed records that trial as crashed. Like the rollout
# recorder it writes each trial's record and videos to trials/trial_<offset + i>/ (offset from
# BHP_TRIAL_OFFSET), and with a resume request in its directory it keeps the trials its records
# say finished.
FAKE_WORKER=r'''
import argparse,json,os,pathlib,sys,time
p=argparse.ArgumentParser();p.add_argument('--n-tries',type=int);p.add_argument('--seed',type=int);p.add_argument('--out');p.add_argument('--bhddl-activity');p.add_argument('--checkpoint');p.add_argument('--fail-seed',type=int,default=-1);p.add_argument('--crash-seed',type=int,default=-1);p.add_argument('--bhddl-problem',type=int)
a=p.parse_args();root=pathlib.Path(a.out);episodes=[];kept={};offset=int(os.environ.get('BHP_TRIAL_OFFSET','0'))
with open(root/'launches','a') as f:f.write('launch\n')
if (root/'resume_requested.json').exists():
 for path in root.glob('trials/*/trial.json'):
  record=json.loads(path.read_text())
  if record['error'] is None:kept[record['result']['trial_index']]=record['result']
for i in range(a.n_tries):
 if a.seed+i==a.fail_seed:sys.exit(7)
 row=dict(trial_index=i,seed=a.seed+i,task=a.bhddl_activity,total_stages=3,success=(a.seed+i)%2==0,ticks=10,wall_seconds=1,simulated_seconds=.2,max_stage=1,final_stage=1,final_progress=.5,termination_reason='timeout')
 record=root/'trials'/f'trial_{offset+i:04d}';record.mkdir(parents=True,exist_ok=True)
 if i in kept:row=kept[i]
 else:
  (record/'rollout.npz').write_bytes(f'seed={a.seed+i}'.encode())
  if a.seed+i==a.crash_seed:row.update(videos=None,success=False,termination_reason='exception')
  else:
   videos={}
   for view in ('robot','third_person'):
    file=record/f'{view}.mp4';file.write_bytes(f'seed={a.seed+i},view={view}'.encode());videos[view]={'path':str(file)}
   row['videos']=videos
 (record/'trial.json').write_text(json.dumps({'result':row,'error':'boom' if row['termination_reason']=='exception' else None,'provenance':{'checkpoint':a.checkpoint,'args':{'n_tries':a.n_tries},'settle_ticks':int(os.environ.get('BHP_SETTLE_TICKS') or 100),'environment':{k:v for k,v in os.environ.items() if k=='BH_PHYSICS_SOLVER'},**({} if a.bhddl_problem is None else {'bhddl_problem':a.bhddl_problem})}}))
 episodes.append(row)
 d={'episodes':episodes,'config':{'max_ticks':10},'video':{'enabled':True}}
 temp=root/'tmp.json';temp.write_text(json.dumps(d));temp.replace(root/'metrics.json')
 time.sleep(.01)
'''

def writer(root,episodes,**kwargs):
 finished=[e for e in episodes if e['termination_reason']!='exception']
 successes=sum(e['success'] for e in finished)
 aggregate=dict(attempts=len(finished),successes=successes,success_rate=successes/len(finished) if finished else 0)
 (root/'metrics.json').write_text(json.dumps(dict(episodes=episodes,config=kwargs['config'],aggregate=aggregate)))

def videos(out):
 return {str(p.relative_to(out)):p for p in sorted(out.glob('trials/trial_*/*.mp4'))}

class ParallelRolloutTests(unittest.TestCase):
 def setUp(self):
  root=os.environ.get('BHP_TEST_BH_ROOT')
  self.simulator=Path(root).expanduser().resolve() if root else None
  home=self.enterContext(tempfile.TemporaryDirectory())
  self.enterContext(patch.dict(os.environ,clear=True,HOME=home,TMPDIR=home,PYTHONNOUSERSITE='1'))

 def command(self,root,fail=-1,crash=-1):
  worker=root/'fake_worker.py';worker.write_text(FAKE_WORKER)
  return [sys.executable,str(worker),'--n-tries','20','--seed','42','--out',str(root/'output'),'--bhddl-activity','clean_up_desktop','--checkpoint','ckpt','--fail-seed',str(fail),'--crash-seed',str(crash)]
 def test_balanced_coverage(self):
  for n in (1,5,20,23):
   for workers in (1,2,5,10,20):
    parts=m.partitions(n,workers)
    self.assertEqual([i for start,count in parts for i in range(start,start+count)],list(range(n)))
    self.assertLessEqual(max(c for _,c in parts)-min(c for _,c in parts),1)
 def test_twenty_trials_unique_seeds_and_videos(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);
   write_outputs=writer
   if self.simulator:
    with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
     from test_simulator_contract import simulator_evaluator
    write_outputs=self.enterContext(simulator_evaluator(self.simulator)).write_outputs
   m.run(self.command(root),5,write_outputs)
   out=root/'output';doc=json.loads((out/'metrics.json').read_text())
   self.assertEqual([e['seed'] for e in doc['episodes']],list(range(42,62)))
   self.assertEqual([e['trial_index'] for e in doc['episodes']],list(range(20)))
   self.assertEqual(doc['config']['n_tries_requested'],20)
   self.assertEqual(len(videos(out)),40)
   self.assertEqual(len(list(out.glob('*.mp4'))),0)
   self.assertEqual(doc['aggregate']['attempts'],20)
   self.assertEqual(doc['aggregate']['successes'],10)
   self.assertEqual(doc['aggregate']['success_rate'],.5)
   for e in doc['episodes']:
    trial=out/'trials'/f"trial_{e['trial_index']:04d}"
    self.assertEqual(len(e["videos"]),2)
    for view,video in e['videos'].items():
     self.assertEqual(Path(video['path']),trial/f'{view}.mp4')
     self.assertEqual(Path(video['path']).read_text(),f"seed={e['seed']},view={view}")
    # Each published trial has its data and a trial.json carrying this evaluation's row.
    self.assertEqual((trial/'rollout.npz').read_text(),f"seed={e['seed']}")
    record=json.loads((trial/'trial.json').read_text())['result']
    self.assertEqual((record['trial_index'],record['seed']),(e['trial_index'],e['seed']))
 def test_failure_does_not_report_twenty_trials(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)
   with self.assertRaises(RuntimeError):m.run(self.command(root,fail=43),2,writer)
   doc=json.loads((root/'output'/'metrics.json').read_text())
   self.assertLess(len(doc['episodes']),20)
   self.assertEqual(doc['config']['n_tries_requested'],20)
 def test_resume_preserves_completed_trials_and_videos(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);command=self.command(root,fail=45)
   with self.assertRaises(RuntimeError):m.run(command,2,writer)
   out=root/'output';before={k:(p.stat().st_ino,p.read_bytes()) for k,p in videos(out).items()}
   self.assertTrue(before)
   m.run(self.command(root),2,writer,resume=True)
   doc=json.loads((out/'metrics.json').read_text())
   self.assertEqual([e['seed'] for e in doc['episodes']],list(range(42,62)))
   self.assertEqual(len(videos(out)),40)
   for name,value in before.items():self.assertEqual(((out/name).stat().st_ino,(out/name).read_bytes()),value)
   m.run(self.command(root),2,writer,resume=True)
   self.assertEqual(len(json.loads((out/'metrics.json').read_text())['episodes']),20)
 def test_resume_uses_only_workers_below_the_output_root(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)/'workers'
   root.mkdir()
   command=self.command(root)
   m.run(command,2,writer)
   published=root/'output/trials/trial_0000/trial.json'
   record=json.loads(published.read_text())
   record['provenance']['settle_ticks']=0
   published.unlink()
   published.write_text(json.dumps(record))
   m.run(command,2,writer,resume=True)
 def test_resume_refuses_trials_recorded_with_another_settle(self):
  # Worker 0000 recorded trials under settle 0 and worker 0010 none: without the
  # launcher's check, a new 0010 would settle 100 beside 0000's unsettled trials.
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)
   old=os.environ.get('BHP_SETTLE_TICKS')
   os.environ['BHP_SETTLE_TICKS']='0'
   try:
    with self.assertRaises(RuntimeError):m.run(self.command(root,fail=52),2,writer)
   finally:
    if old is None:os.environ.pop('BHP_SETTLE_TICKS',None)
    else:os.environ['BHP_SETTLE_TICKS']=old
   with self.assertRaisesRegex(ValueError,'settle_ticks=0, but this run settles 100'):
    m.run(self.command(root),2,writer,resume=True)
 def test_resume_refuses_unreadable_or_unsettled_worker_before_publication(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)
   path=root/'output/workers/0000/trials/trial_0000/trial.json'
   path.parent.mkdir(parents=True)
   for text,reason in [('broken','Cannot check resume settings'),('{"provenance":{"checkpoint":"ckpt"}}','no settle')]:
    with self.subTest(reason=reason):
     path.write_text(text)
     with self.assertRaisesRegex(ValueError,reason):
      m.run(self.command(root),2,writer,resume=True)
     self.assertFalse((root/'output/metrics.json').exists())
     self.assertFalse((root/'output/workers/0010').exists())
 def test_resume_refuses_trials_recorded_with_another_solver(self):
  # Worker 0000 finished under PGS (BH_PHYSICS_SOLVER unset) and is not started again on a
  # resume; without the launcher's check a new 0010 would run Newton beside it.
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)
   old=os.environ.pop('BH_PHYSICS_SOLVER',None)
   try:
    with self.assertRaises(RuntimeError):m.run(self.command(root,fail=52),2,writer)
    os.environ['BH_PHYSICS_SOLVER']='newton'
    with self.assertRaisesRegex(ValueError,'physics solver pgs, but this run uses newton'):
     m.run(self.command(root),2,writer,resume=True)
    os.environ['BH_PHYSICS_SOLVER']='pgs'
    m.run(self.command(root),2,writer,resume=True)  # the same solver resumes
   finally:
    if old is None:os.environ.pop('BH_PHYSICS_SOLVER',None)
    else:os.environ['BH_PHYSICS_SOLVER']=old
 def test_isaac_workers_expect_rendered_settle_ticks(self):
  isaac=['python','scripts/policy_eval_isaac.py','--n-tries','1']
  old=os.environ.pop('BHP_SETTLE_RENDER_TICKS',None)
  try:
   self.assertEqual(m.expected_settle_render_ticks(isaac,100),20)
   self.assertEqual(m.expected_settle_render_ticks(isaac,5),5)
   self.assertEqual(m.expected_settle_render_ticks(isaac,0),0)
   self.assertEqual(m.expected_settle_render_ticks(['python','-m','behavior_humanoid.rollout.policy_eval_sync'],100),0)
  finally:
   if old is not None:os.environ['BHP_SETTLE_RENDER_TICKS']=old
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);path=root/'output/workers/0000/trials/trial_0000/trial.json'
   path.parent.mkdir(parents=True)
   path.write_text(json.dumps({'provenance':{'checkpoint':'ckpt','settle_ticks':100}}))
   with self.assertRaisesRegex(ValueError,'settle_render_ticks=0.*renders 20'):
    m.run(self.command(root)+['policy_eval_isaac.py'],2,writer,resume=True)
 def test_resume_reruns_a_crashed_trial_in_its_own_worker(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);out=root/'output'
   m.run(self.command(root,crash=45),2,writer)
   crashed=lambda doc:[e['seed'] for e in doc['episodes'] if e['termination_reason']=='exception']
   self.assertEqual(crashed(json.loads((out/'metrics.json').read_text())),[45])
   before={k:p.stat().st_ino for k,p in videos(out).items()}
   self.assertEqual(len(before),38)
   m.run(self.command(root),2,writer,resume=True)
   doc=json.loads((out/'metrics.json').read_text())
   self.assertEqual([e['seed'] for e in doc['episodes']],list(range(42,62)))
   self.assertEqual(crashed(doc),[])
   self.assertEqual(len(videos(out)),40)
   for name,inode in before.items():self.assertEqual((out/name).stat().st_ino,inode)
   # The rerun crashed trial's published record is the new one, not the crash.
   crashed_trial=out/'trials'/'trial_0003'
   self.assertEqual(json.loads((crashed_trial/'trial.json').read_text())['result']['termination_reason'],'timeout')
   self.assertTrue(os.path.samefile(crashed_trial/'rollout.npz',out/'workers'/'0000'/'trials'/'trial_0003'/'rollout.npz'))
   # Only the worker holding the crash ran again, in its own directory, asked to keep the rest.
   first,second=out/'workers'/'0000',out/'workers'/'0010'
   self.assertEqual(((first/'launches').read_text().count('launch'),(second/'launches').read_text().count('launch')),(2,1))
   self.assertEqual(json.loads((first/m.RESUME_FILE).read_text()),
                    {'--n-tries':'10','--seed':'42','--checkpoint':'ckpt','--bhddl-activity':'clean_up_desktop'})
   self.assertFalse(list((out/'workers').glob('*.interrupted-*')))
 def assert_resumed(self,out):
  doc=json.loads((out/'metrics.json').read_text())
  self.assertEqual([e['seed'] for e in doc['episodes']],list(range(42,62)))
  self.assertEqual([e for e in doc['episodes'] if e['termination_reason']=='exception'],[])
  self.assertEqual(len(videos(out)),40)
  self.assertEqual(len(list(out.glob('trials/trial_*/rollout.npz'))),20)
  self.assertFalse(list((out/'workers').glob('*.interrupted-*')))
 def test_resume_finishes_a_worker_stopped_after_a_crash(self):
  # Worker 0000 crashes on seed 45 and dies on 47: its rerun covers its whole slice of 10.
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);out=root/'output'
   with self.assertRaises(RuntimeError):m.run(self.command(root,fail=47,crash=45),2,writer)
   m.run(self.command(root),2,writer,resume=True)
   self.assert_resumed(out)
   self.assertEqual(json.loads((out/'workers'/'0000'/m.RESUME_FILE).read_text())['--n-tries'],'10')
 def test_resume_survives_an_interrupted_rerun(self):
  # A rerun stopped before reaching its crashed trial leaves metrics listing fewer trials.
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);out=root/'output'
   m.run(self.command(root,crash=45),2,writer)
   metrics=out/'workers'/'0000'/'metrics.json';doc=json.loads(metrics.read_text())
   doc['episodes']=doc['episodes'][:3];metrics.write_text(json.dumps(doc))
   m.run(self.command(root),2,writer,resume=True)
   self.assert_resumed(out)
 def test_a_problem_never_shares_an_output_directory_with_another(self):
  # The fake worker records bhddl_problem only when given the flag: a record without one ran 0.
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);out=root/'output';problem1=lambda c:c+['--bhddl-problem','1']
   self.assertEqual((m.command_problem(self.command(root)),m.command_problem(problem1(self.command(root)))),(0,1))
   with self.assertRaises(RuntimeError):m.run(self.command(root,fail=55),2,writer)
   for resume in (True,False):
    with self.subTest(resume=resume):
     with self.assertRaisesRegex(ValueError,'ran BHDDL problem 0, but this run evaluates problem 1'):
      m.run(problem1(self.command(root)),2,writer,resume=resume)
   self.assertFalse((out/'workers'/'0010'/'resume_requested.json').exists())
   m.run(self.command(root),2,writer,resume=True)  # problem 0 resumes as before
   self.assertEqual(len(json.loads((out/'metrics.json').read_text())['episodes']),20)
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);out=root/'output'
   with self.assertRaises(RuntimeError):m.run(problem1(self.command(root,fail=55)),2,writer)
   with self.assertRaisesRegex(ValueError,'ran BHDDL problem 1, but this run evaluates problem 0'):
    m.run(self.command(root),2,writer,resume=True)
   m.run(problem1(self.command(root)),2,writer,resume=True)
   # The worker run again in place was asked for its problem too.
   intent=json.loads((out/'workers'/'0010'/'resume_requested.json').read_text())
   self.assertEqual(intent['--bhddl-problem'],'1')
   # The request sbatch_rollout.sh writes for the whole evaluation (RESUME=1).
   intent={'--n-tries':'20','--seed':'42','--checkpoint':'ckpt','--bhddl-activity':'clean_up_desktop','--bhddl-problem':'1'}
   m.check_intent(problem1(self.command(root)),intent)
   with self.assertRaisesRegex(ValueError,'mismatch: --bhddl-problem'):m.check_intent(self.command(root),intent)
   intent.pop('--bhddl-problem')
   m.check_intent(self.command(root),intent)  # a request without it asks for problem 0
   with self.assertRaisesRegex(ValueError,'mismatch: --bhddl-problem'):m.check_intent(problem1(self.command(root)),intent)
 def test_resume_marker_must_match_the_activity(self):
  with tempfile.TemporaryDirectory() as d:
   command=self.command(Path(d))
   intent={'--bhddl-activity':'clean_up_desktop','--checkpoint':'ckpt','--seed':'42','--n-tries':'20'}
   m.check_intent(command,intent)
   intent['--bhddl-activity']='other'
   with self.assertRaisesRegex(ValueError,'mismatch: --bhddl-activity'):
    m.check_intent(command,intent)

 def test_custom_resume_validates_even_when_every_worker_finished(self):
  from behavior_humanoid_policy.checkpoint.run_layout import custom_identity
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)
   command=m.set_arg(self.command(root),'--checkpoint',root)
   (root/'dataset_fps.json').write_text('{"fps":10}')
   m.run(command,2,writer)
   out=root/'output'
   previous=(out/'metrics.json').stat().st_mtime_ns
   with patch.dict(os.environ,POLICY_BACKEND='custom',BODY_CONTROL='sonic',
                   BHP_CUSTOM_FACTORY='example:build',BHP_ROLLOUT_WRIST='1'):
    with self.assertRaisesRegex(ValueError,'custom'):
     m.run(command,2,writer,resume=True)
    self.assertEqual((out/'metrics.json').stat().st_mtime_ns,previous)
    identity=custom_identity(root,os.environ)
    for path in out.rglob('trial.json'):
     trial=json.loads(path.read_text())
     trial['provenance']['custom']=identity
     path.write_text(json.dumps(trial))
    m.run(command,2,writer,resume=True)
    path=out/'workers/0010/trials/trial_0019/trial.json'
    trial=json.loads(path.read_text())
    trial['provenance']['custom']['factory']='other:build'
    path.write_text(json.dumps(trial))
    with self.assertRaisesRegex(ValueError,'custom'):
     m.run(command,2,writer,resume=True)
   for log in (out/'workers').glob('*/launches'):
    self.assertEqual(log.read_text().count('launch'),1)

 def test_resume_checks_saved_workers_before_launch_or_publication(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)
   record=root/'output/workers/0000/trials/trial_0000/trial.json'
   record.parent.mkdir(parents=True)
   for field,changed in (('checkpoint','other'),('body_control','joint')):
    with self.subTest(field=field):
     record.write_text(json.dumps({'provenance':{field:changed,'settle_ticks':100}}))
     with self.assertRaisesRegex(ValueError,'new OUT_DIR'):
      m.run(self.command(root),2,writer,resume=True)
     self.assertFalse((root/'output/metrics.json').exists())
     self.assertFalse((root/'output/workers/0010').exists())

 def test_refuse_previous_output(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);command=self.command(root);(root/'output').mkdir();(root/'output'/'metrics.json').write_text('{}')
   with self.assertRaises(ValueError):m.run(command,5,writer)

if __name__=='__main__':unittest.main()
