"""Export detection rates at matched alert rates with paired intervals."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.combination_tables import combined_detection

if __name__=="__main__":
    a=arguments("Combined detection")
    write(combined_detection(a.tables),a,"combined_detection")
