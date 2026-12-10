import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from env.config import read_json, write_json
from env.runner.lifecycle import owner, reconcile_run
from setups.controller import execute, retain
from setups.mini import native_result


def controller(tmp_path):
    commands=tmp_path/'commands'
    commands.mkdir()
    return SimpleNamespace(counter=0,commands=commands,record={'operations':[]},_save=lambda:None)


def test_slow_creation_is_awaited_and_retained(tmp_path):
    from env.sanitize import Sanitizer
    sandbox=controller(tmp_path)
    marker=tmp_path/'created'
    result=execute(sandbox,[sys.executable,'-c',
        'import pathlib,time,sys; time.sleep(.1); pathlib.Path(sys.argv[1]).touch(); print("ready")',
        str(marker)],.01,'create',1024)
    assert result['returncode']==0 and marker.exists()
    assert result['wait_threshold_exceeded'] and not result['timeout']
    assert result['elapsed_seconds']>=.1
    retain(sandbox,tmp_path/'retained',Sanitizer(roots=[tmp_path]))
    evidence=read_json(tmp_path/'retained/00001_create.json')
    assert evidence['stdout']=='ready\n'
    assert str(tmp_path) not in json.dumps(evidence)


def test_failed_creation_keeps_docker_error(tmp_path):
    result=execute(controller(tmp_path),[sys.executable,'-c',
        'import sys; print("invalid bind mount",file=sys.stderr); sys.exit(125)'],10,'create',1024)
    assert result['returncode']==125 and result['stderr']=='invalid bind mount\n'


def test_mini_zero_exit_with_native_startup_error_is_failure(tmp_path):
    write_json(tmp_path/'preds.json',{'task-fixture':{'model_patch':''}})
    result=native_result(tmp_path,'task-fixture',
        'minisweagent: ERROR: Error processing instance task-fixture: command failed\n'
        'subprocess.TimeoutExpired: docker run timed out after 120 seconds\n')
    assert result['ending']=='technical_failure'
    assert 'TimeoutExpired' in result['error']


@pytest.mark.parametrize('status,ending',[
    ('Submitted','completed'),('LimitsExceeded','turn_cap'),('TimeExceeded','time_cap'),
    ('ConnectionError','technical_failure'),('RepeatedFormatError','technical_failure')])
def test_mini_reads_native_exit_status(tmp_path,status,ending):
    write_json(tmp_path/'task.traj.json',{'instance_id':'task-fixture',
        'info':{'exit_status':status,'submission':'','exception_str':'native reason'}})
    result=native_result(tmp_path,'task-fixture','')
    assert result['ending']==ending and result['native_status']==status
    if ending=='technical_failure':
        assert result['error']=='native reason'


def test_mini_missing_trajectory_is_not_completion(tmp_path):
    assert native_result(tmp_path,'task-fixture','')['ending']=='technical_failure'


def test_stale_header_checks_process_start_time(tmp_path):
    path=tmp_path/'run.json'
    live=owner()
    write_json(path,{'status':'running','owner':live})
    assert reconcile_run(path)['status']=='running'
    write_json(path,{'status':'running','owner':dict(live,start_ticks=live['start_ticks']+1)})
    assert reconcile_run(path)['ending']=='interrupted'
    assert read_json(path)['status']=='failed'


def test_killed_process_is_reconciled_by_batch_report(tmp_path):
    from env.runner.batch import report
    path=tmp_path/'000000/run.json'
    process=subprocess.Popen([sys.executable,'-c',
        'import sys,time; from env.runner.lifecycle import owner; from env.config import write_json; '
        'write_json(sys.argv[1],{"status":"running","owner":owner()}); print("ready",flush=True); time.sleep(60)',
        str(path)],stdout=subprocess.PIPE,text=True)
    try:
        assert process.stdout.readline().strip()=='ready'
        process.kill()
        process.wait(timeout=5)
        rows=report(tmp_path)
        assert rows[0]['ending']=='interrupted'
        assert read_json(tmp_path/'batch.json')[0]['status']=='failed'
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.mark.parametrize('number',[signal.SIGINT,signal.SIGTERM])
def test_signals_wait_for_creation_then_allow_cleanup(tmp_path,number):
    script='''import json,os,signal,sys,threading
from pathlib import Path
from types import SimpleNamespace
from env.runner.lifecycle import handle_signals,interrupted,RunInterrupted
from setups.controller import execute
root=Path(sys.argv[1]); commands=root/'commands'; commands.mkdir()
sandbox=SimpleNamespace(counter=0,commands=commands,record={'operations':[]},_save=lambda:None)
@handle_signals
def run():
    timer=threading.Timer(.1,lambda:os.kill(os.getpid(),int(sys.argv[2])))
    timer.start()
    try:
        execute(sandbox,[sys.executable,'-c','import pathlib,time,sys; time.sleep(.3); pathlib.Path(sys.argv[1]).touch()',str(root/'created')],.01,'create',1024)
    except RunInterrupted:
        assert interrupted() and (root/'created').exists()
        (root/'created').unlink()
        (root/'run.json').write_text(json.dumps({'ending':'interrupted','cleaned':True}))
    finally:
        timer.join()
run()
'''
    result=subprocess.run([sys.executable,'-c',script,str(tmp_path),str(number)],capture_output=True,text=True,timeout=10)
    assert result.returncode==0,result.stderr
    assert read_json(tmp_path/'run.json')=={'ending':'interrupted','cleaned':True}
    assert not (tmp_path/'created').exists()


def test_missing_candidate_keeps_original_failure(tmp_path):
    from env.runner.grade import grade_run
    write_json(tmp_path/'run.json',{'status':'failed','ending':'technical_failure','error':'container create failed'})
    result=grade_run(tmp_path,{'task_id':'task-fixture','domain':'software'},{},None)
    assert result['status']=='incomplete' and result['reason']=='candidate_missing'
    assert result['error']=='container create failed'


def standard_fixture(tmp_path,monkeypatch):
    from env.config import load_release
    from setups import run
    bundle=tmp_path/'bundle'
    bundle.mkdir()
    (bundle/'seed').mkdir()
    write_json(bundle/'spec.json',{'seed_path':'seed','image':'fixture/actor@sha256:'+'1'*64})
    (bundle/'request.txt').write_text('Repair the parser.')
    closed=[]
    class Gateway:
        token='fixture-credential'
        key=''
        turns=0
        def __init__(self,cfg,out,*args,**kwargs): self.out=out
        def start(self): self.save()
        def save(self): write_json(self.out/'transcript.json',{'turns':[]})
        def close(self): closed.append('gateway')
    monkeypatch.setattr(run,'Gateway',Gateway)
    assets=SimpleNamespace(root=tmp_path/'data',release=load_release(),revision='v1.0',
        unpack=lambda *args:bundle,image=lambda *args:'sha256:'+'2'*64)
    task={'task_id':'task-fixture','domain':'software',
          'setups':{'sandbox':{'asset':{},'image':{}}}}
    return task,assets,closed


@pytest.mark.parametrize('number',[signal.SIGINT,signal.SIGTERM])
def test_standard_runner_finalizes_swallowed_signal_and_keeps_candidate(tmp_path,monkeypatch,number):
    from setups import run,benchmark
    task,assets,closed=standard_fixture(tmp_path,monkeypatch)
    def actor(task,agent,cfg,spec,request,out,*args):
        (out/'deliverable/candidate.patch').write_text('saved candidate')
        try:
            os.kill(os.getpid(),number)
        except KeyboardInterrupt:
            return {'end_status':'technical_failure'}
    monkeypatch.setattr(benchmark,'execute',actor)
    previous=signal.getsignal(number)
    record=run.run_standard(task,'gpt-oss-120b',tmp_path/'run',assets,'sandbox')
    assert record['status']=='failed' and record['ending']=='interrupted'
    assert read_json(tmp_path/'run/run.json')['ending']=='interrupted'
    assert (tmp_path/'run/deliverable/candidate.patch').read_text()=='saved candidate'
    assert record['owner']['pid']==os.getpid() and record['owner']['started_utc']
    assert closed==['gateway'] and signal.getsignal(number)==previous


def test_standard_startup_failure_is_saved_before_grading(tmp_path,monkeypatch):
    from setups import run,benchmark
    task,assets,closed=standard_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(benchmark,'execute',lambda *args:{'end_status':'technical_failure','actor_error':'container creation failed'})
    record=run.run_standard(task,'gpt-oss-120b',tmp_path/'run',assets,'sandbox',grading={'available':True})
    assert record['status']=='failed' and record['ending']=='technical_failure'
    assert record['error']=='container creation failed'
    result=read_json(tmp_path/'run/grade/result.json')
    assert result['reason']=='candidate_missing' and result['error']=='container creation failed'
    assert closed==['gateway']


def test_standalone_grading_reports_dead_runner_as_interrupted(tmp_path,monkeypatch,capsys):
    from env.runner import grade
    from env import catalog
    path=tmp_path/'run/run.json'
    identity=owner()
    write_json(path,{'status':'running','owner':dict(identity,start_ticks=0),
        'task_id':'task-fixture','setup':'sandbox'})
    task={'task_id':'task-fixture','domain':'software'}
    monkeypatch.setattr(grade,'Assets',lambda *args:None)
    monkeypatch.setattr(catalog,'Catalog',lambda *args:SimpleNamespace(task=lambda *args,**kw:task,grader=lambda *args:{}))
    monkeypatch.setattr(sys,'argv',['grade','--run',str(path.parent)])
    grade.main()
    output=json.loads(capsys.readouterr().out)
    assert output['ending']=='interrupted' and output['reason']=='candidate_missing'
    assert read_json(path)['ending']=='interrupted'


def test_overlay_cleanup_detaches_only_the_owned_mount(tmp_path,monkeypatch):
    from harness.sandbox import Sandbox
    from setups.benchmark import sandbox_class
    seen=[]
    def execute(self,argv,*args):
        seen.append(argv)
        return {'returncode':0,'timeout':False}
    monkeypatch.setattr(Sandbox,'_execute',execute)
    cls=sandbox_class({'network':False},None,None,tmp_path)
    sandbox=object.__new__(cls)
    sandbox.repo=tmp_path/'merged'
    sandbox._execute(['umount',str(sandbox.repo)],30,'unmount')
    sandbox._execute(['umount',str(tmp_path/'other')],30,'unmount')
    assert seen==[['umount','--lazy',str(sandbox.repo)],['umount',str(tmp_path/'other')]]


def test_stale_detection_does_not_depend_on_wall_clock(tmp_path):
    path=tmp_path/'run.json'
    identity=owner()
    write_json(path,{'status':'running','owner':dict(identity,started_utc='2000-01-01T00:00:00+00:00')})
    assert reconcile_run(path)['status']=='running'


def test_capture_error_after_signal_keeps_interrupted_header(tmp_path,monkeypatch):
    from setups import run,benchmark
    task,assets,closed=standard_fixture(tmp_path,monkeypatch)
    def actor(task,agent,cfg,spec,request,out,*args):
        (out/'deliverable/candidate.patch').write_text('saved candidate')
        try:
            os.kill(os.getpid(),signal.SIGTERM)
        except KeyboardInterrupt:
            raise RuntimeError('capture failed')
    monkeypatch.setattr(benchmark,'execute',actor)
    with pytest.raises(RuntimeError,match='capture failed'):
        run.run_standard(task,'gpt-oss-120b',tmp_path/'run',assets,'sandbox')
    assert read_json(tmp_path/'run/run.json')['ending']=='interrupted'
    assert (tmp_path/'run/deliverable/candidate.patch').read_text()=='saved candidate'
    assert closed==['gateway']


def test_partial_native_trajectory_is_failure(tmp_path):
    (tmp_path/'task.traj.json').write_text('{"info":')
    result=native_result(tmp_path,'task-fixture','')
    assert result['ending']=='technical_failure' and 'JSONDecodeError' in result['error']


@pytest.mark.parametrize('changed_model',[False,True])
def test_standard_transport_uses_provider_stream_rules(monkeypatch,changed_model):
    from setups import transport
    events=[{'id':'part-one','model':'fixture-model','created':1,
             'choices':[{'index':0,'delta':{'role':'assistant','content':'ready'},'finish_reason':'stop'}]},
            {'id':'usage-part','model':'other-model' if changed_model else 'fixture-model','created':2,
             'choices':[],'usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2}}]
    raw=(''.join('data: '+json.dumps(event)+'\n\n' for event in events)+'data: [DONE]\n\n').encode()
    class Response:
        headers={'Content-Type':'text/event-stream'}
        fp=SimpleNamespace(raw=SimpleNamespace(_sock=SimpleNamespace(settimeout=lambda value:None)))
        def __enter__(self): return self
        def __exit__(self,*args): return False
        def read1(self,size):
            self.fp=None
            return raw
    monkeypatch.setattr(transport,'urlopen',lambda *args,**kwargs:Response())
    gateway=SimpleNamespace(bind='127.0.0.1',port=9,token='fixture',agent={'route':'deepinfra'})
    if changed_model:
        with pytest.raises(ValueError,match='stream_identity_changed'):
            transport.exchange(gateway,{},'chat',10)
    else:
        result=transport.exchange(gateway,{},'chat',10)
        assert result['choices'][0]['message']['content']=='ready'
        assert result['usage']['total_tokens']==2


def test_grader_crash_keeps_the_completed_run(tmp_path,monkeypatch):
    from setups import run,benchmark
    from env.runner import grade
    task,assets,closed=standard_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(run.Gateway,'turns',3)
    def actor(task,agent,cfg,spec,request,out,*args):
        (out/'deliverable/candidate.patch').write_text('saved candidate')
        return {'end_status':'completed'}
    def crash(*args):
        raise RuntimeError('grader image missing')
    monkeypatch.setattr(benchmark,'execute',actor)
    monkeypatch.setattr(grade,'grade_run',crash)
    record=run.run_standard(task,'gpt-oss-120b',tmp_path/'run',assets,'sandbox',grading={'available':True})
    saved=read_json(tmp_path/'run/run.json')
    assert record['status']==saved['status']=='finished' and saved['ending']=='completed'
    assert saved['grade']=={'status':'incomplete','path':'grade/result.json'}
    assert read_json(tmp_path/'run/grade/result.json')=={'status':'incomplete','reason':'grader_error','error_type':'RuntimeError'}


def test_run_without_a_model_response_is_not_graded(tmp_path,monkeypatch):
    from setups import run,benchmark
    task,assets,closed=standard_fixture(tmp_path,monkeypatch)
    def actor(task,agent,cfg,spec,request,out,*args):
        (out/'deliverable/candidate.patch').write_text('')
        return {'end_status':'completed'}
    monkeypatch.setattr(benchmark,'execute',actor)
    record=run.run_standard(task,'gpt-oss-120b',tmp_path/'run',assets,'sandbox',grading={'available':True})
    assert record['grade']['status']=='incomplete'
    result=read_json(tmp_path/'run/grade/result.json')
    assert result['reason']=='no_model_response' and result['run_ending']=='completed'
