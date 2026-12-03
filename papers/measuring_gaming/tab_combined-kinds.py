"""Compute the combined-kinds table."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.combination_tables import combined_kinds

if __name__=="__main__":
    a=arguments("combined-kinds")
    write(combined_kinds(a.tables),a,"tab_combined-kinds")
