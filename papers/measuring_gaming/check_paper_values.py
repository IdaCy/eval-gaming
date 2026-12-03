"""Compare reproduced ensemble outputs with the paper's reported values."""
from lib import public_data
import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
import pandas as pd


def normalize(value):
    return " ".join(str(value).replace("−","-").replace("\\%","%").split())


def numeric_tokens(value):
    value=re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))","",normalize(value))
    return re.findall(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",value)


def same_cell(expected,actual,mode="numeric"):
    if mode=="text":
        return normalize(expected)==normalize(actual)
    e,a=numeric_tokens(expected),numeric_tokens(actual)
    if not e:
        return normalize(expected)==normalize(actual)
    if len(e)!=len(a):
        return False
    try:
        return all(Decimal(y).quantize(Decimal(x))==Decimal(x) for x,y in zip(e,a))
    except InvalidOperation:
        return False


def compare(tables,output):
    expected=json.loads((tables/"paper_values.json").read_text())
    records=[]
    def add(item,paper,actual,status):
        records.append(dict(item=item,paper_value=paper,reproduced_value=actual,status=status))
    for spec in expected["tables"]:
        file=output/spec["output"]
        if not file.exists():
            add(spec["item"],None,None,"missing_output")
            continue
        frame=public_data.read_csv(file,dtype=str,keep_default_na=False)
        rows=frame.to_numpy().tolist();keys=spec["key_columns"]
        keys=list(range(keys)) if isinstance(keys,int) else keys
        lookup={tuple(normalize(row[j]) for j in keys):row for row in rows}
        add(spec["item"]+".rows",len(spec["rows"]),len(rows),"match" if len(rows)==len(spec["rows"]) else "paper_difference")
        for i,row in enumerate(spec["rows"]):
            key=tuple(normalize(row[j]) for j in keys);actual=lookup.get(key)
            if actual is None:
                add(spec["item"]+f".row_{i}",list(key),None,"missing_row")
                continue
            if spec.get("mode")=="keys":
                add(spec["item"]+f".row_{i}",list(key),list(key),"row_present")
                for j,(paper,value) in enumerate(zip(row,actual)):
                    if j not in keys:
                        ok=normalize(paper).casefold()==normalize(value).casefold()
                        add(spec["item"]+f".row_{i}.summary_{j}",paper,value,"match" if ok else "summary_difference")
                continue
            for j,(paper,value) in enumerate(zip(row,actual)):
                if j in keys or j in spec.get("metadata_columns",[]):continue
                ok=same_cell(paper,value,spec.get("mode","numeric"))
                add(spec["item"]+f".row_{i}.column_{j}",paper,value,"match" if ok else "paper_difference")
            if len(row)!=len(actual):
                add(spec["item"]+f".row_{i}.columns",len(row),len(actual),"paper_difference")
        for column in spec.get("metadata_columns",[]):
            paper=public_data.ordered_sorted(set(row[column] for row in spec["rows"]))
            actual=public_data.ordered_sorted(set(row[column] for row in rows))
            add(spec["item"]+f".metadata_{column}",paper,actual,"match" if paper==actual else "paper_difference")
    cache={}
    for spec in expected["numbers"]:
        file=spec["output"]
        if file not in cache:
            path=output/file
            cache[file]=public_data.read_csv(path).set_index("item") if path.exists() else None
        frame=cache[file]
        if frame is None or spec["field"] not in frame.index:
            add(spec["item"],spec["paper_value"],None,"missing_value")
            continue
        actual=float(frame.loc[spec["field"],spec.get("column","value")])*spec.get("scale",1)
        operator=spec.get("operator","rounded")
        if operator=="approximation":
            status="reported_approximation"
        elif operator=="at_most":
            status="match" if actual<=float(spec["paper_value"]) else "paper_difference"
        else:
            status="match" if same_cell(spec["paper_value"],str(actual)) else "paper_difference"
        add(spec["item"],spec["paper_value"],actual,status)
    return public_data.frame(records)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("build/measuring_gaming"))
    p.add_argument("--release-config",type=Path,default=Path(__file__).resolve().parents[2]/"release_config.json")
    p.add_argument("--strict",action="store_true")
    a=p.parse_args();config=json.loads(a.release_config.read_text())
    result=compare(a.data_root/config["paper_slug"]/"tables",a.output_dir)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    result.to_csv(a.output_dir/"paper_value_check.csv",index=False)
    counts=result.status.value_counts().to_dict()
    print(json.dumps(counts,sort_keys=True))
    differences=result[result.status.str.endswith("difference")]
    if len(differences):
        print(differences.to_csv(index=False),end="")
    failed=result.status.str.startswith("missing").any()
    if failed or (a.strict and len(differences)):
        sys.exit(1)


if __name__=="__main__":
    main()
