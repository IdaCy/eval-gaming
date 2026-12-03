"""Reproduce the joint-strong-agents table."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.paper_tables import TABLES

if __name__=="__main__":
    a=arguments("joint-strong-agents")
    write(TABLES["joint-strong-agents"](a.tables),a,"tab_joint-strong-agents")
