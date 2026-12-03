"""Compute the target-union table."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.combination_tables import target_union

if __name__=="__main__":
    a=arguments("target-union")
    write(target_union(a.tables),a,"tab_target-union")
