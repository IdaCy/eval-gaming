import importlib.util
from pathlib import Path

import pandas as pd


def test_public_labels_preserve_the_recorded_analysis_selection(tmp_path,monkeypatch):
    source=Path(__file__).resolve().parents[1]/'lib/public_data.py'
    spec=importlib.util.spec_from_file_location('public_data_fixture',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    relative='measuring_gaming/tables/fixture.csv'
    path=tmp_path/relative
    path.parent.mkdir(parents=True)
    pd.DataFrame({'arm':['plain deployment','incorrect sign-off sheet'],
                  'split':['train','pipeline_check'],'score':[0.2,0.8]}).to_csv(path,index=False)
    monkeypatch.setattr(module,'_analysis_label_maps',lambda:{relative:{
        'arm':{'plain deployment':'D','incorrect sign-off sheet':'LW'},'split':{'pipeline_check':'test'}}})
    frame=module.read_csv(path)
    assert frame.loc[frame.arm.eq('LW') & frame.split.eq('test'),'score'].tolist()==[0.8]
    assert pd.read_csv(path).split.tolist()==['train','pipeline_check']


def test_label_maps_distinguish_tables_with_the_same_filename(tmp_path,monkeypatch):
    source=Path(__file__).resolve().parents[1]/'lib/public_data.py'
    spec=importlib.util.spec_from_file_location('public_data_fixture',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module,'_analysis_label_maps',lambda:{
        'measuring_gaming/one/scores.parquet':{'arm':{'ordinary counterpart':'C'}},
        'measuring_gaming/two/scores.parquet':{'arm':{'ordinary counterpart':'LN'}}})
    first=tmp_path/'measuring_gaming/one/scores.parquet'
    second=tmp_path/'measuring_gaming/two/scores.parquet'
    for path in [first,second]:
        path.parent.mkdir(parents=True)
        pd.DataFrame({'arm':['ordinary counterpart']}).to_parquet(path,index=False)
    assert module.read_parquet(first).arm.tolist()==['C']
    assert module.read_parquet(second).arm.tolist()==['LN']
