"""Compute the identified-behaviors table from selected feature directions."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.behaviors import identified,qualified

if __name__=="__main__":
    a=arguments("identified-behaviors")
    write(identified(a.tables),a,"tab_identified-behaviors")
    write(qualified(a.tables),a,"qualified_features")
