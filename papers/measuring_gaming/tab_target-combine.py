"""Compute the target-combine table."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.combination_tables import target_combine

if __name__=="__main__":
    a=arguments("target-combine")
    write(target_combine(a.tables),a,"tab_target-combine")
