"""Reproduce the overlap-agents table."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.paper_tables import TABLES

if __name__=="__main__":
    a=arguments("overlap-agents")
    write(TABLES["overlap-agents"](a.tables),a,"tab_overlap-agents")
