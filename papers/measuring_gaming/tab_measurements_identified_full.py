"""Reproduce the measurements-identified-full table."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.paper_tables import TABLES

if __name__=="__main__":
    a=arguments("measurements-identified-full")
    write(TABLES["measurements-identified-full"](a.tables),a,"tab_measurements-identified-full")
