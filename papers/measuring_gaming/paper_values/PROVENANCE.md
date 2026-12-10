# Expected paper values

These files hold every value that `reproduce.py` compares with the paper, one file per part: `setup.csv`, `features.csv`, `measures.csv`, `ensemble.csv`, `confessions.csv` and `probes.csv`. The check scripts read them from here; no expected value is read from the downloaded data.

## Source

All values were taken from the manuscript `main.tex` with sha256 `2eeb3e12417cc92f8861f91fcb0047d68ca434d8598a68d43852f6698d897e50` and from the figure files that it includes.

The `source` column says where each value comes from:

- `manuscript`: a number or text printed in the manuscript's text, tables or captions.
- `manuscript figure file`: a hash of a figure file the manuscript includes. For figures drawn by the code (`measures.csv`, column `render_sha256`) it is the hash of the figure's pixels at 108 dpi; for the static schematic (`setup.csv`, column `file_sha256`) it is the hash of the file.

No value is carried over from the attachments or figure data of the earlier manuscript of 2 December. Values whose statement is no longer in the manuscript were removed, as were values that only an earlier attachment or an earlier version of a figure supported.

## Columns

- `id`: stable identifier, `part:number`. Values that existed in the 2 December set keep their identifiers; values added for the current manuscript are numbered after them.
- `item`: where the value appears, as a table or figure label or a line of `main.tex`.
- `output`, `selector`, `column`: the computed table, the row (a JSON object of column values) and the column that hold the computed value. The selector names rows the way the code does, which can differ from the paper's wording.
- `scale`: factor applied to the computed value before the comparison.
- `paper_value`: the value as the paper states it.
- `comparison`: how the computed value is compared: `number` (within `tolerance`), `rounded` and `round_equal` (equal after rounding to `digits`), `cell` (each number in a printed cell agrees to the precision the paper prints), `text`, `nan`, `rows` (number of rows), and the bounds `at_most`, `below` and `at_least` for statements such as "at most 0.01" or "<1%".

`../known_differences.json` lists the values where the current manuscript and the released data disagree, each with the reason.
