"""Reproduce the joint-settings table."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.paper_tables import TABLES

if __name__=="__main__":
    a=arguments("joint-settings")
    write(TABLES["joint-settings"](a.tables),a,"tab_joint-settings")
