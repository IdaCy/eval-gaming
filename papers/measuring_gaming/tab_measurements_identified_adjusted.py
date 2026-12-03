"""Reproduce the measurements-identified-adjusted table."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.paper_tables import TABLES

if __name__=="__main__":
    a=arguments("measurements-identified-adjusted")
    write(TABLES["measurements-identified-adjusted"](a.tables),a,"tab_measurements-identified-adjusted")
