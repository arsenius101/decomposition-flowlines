"""Excel I/O of pyDEScont, ported to pandas >= 3 / NumPy >= 2 / current openpyxl.

Derived from pyDEScont lib/excelIO.py (BSD 3-Clause, (c) 2020 Matteo Bolognesi,
see ../LICENSE-pyDEScont.txt). Behaviour is unchanged; every edit that is not
a pure translation is marked with "PORT:".
"""
from pathlib import Path

import numpy as np
import pandas as pd


def select_file():
    """Open a dialog box to select the source file. Returns the file path.

    PORT: tkinter is imported lazily so that the module can be used on
    headless machines (tests, servers), where tkinter is often missing.
    """
    import tkinter
    import tkinter.filedialog
    root = tkinter.Tk()
    filename = tkinter.filedialog.askopenfilename(
        title="Open source file",
        filetypes=(("Excel files", "*.xlsx"), ("all files", "*.*")))
    root.destroy()
    return filename


def read_source(source_file, sheet, num_rows, num_cols, rows_to_skip=0):
    """Read a range of cells of an Excel file and return it as a numpy array.

    All data are assumed to start from column "B" of the sheet.

    Parameters:
    source_file       Source Excel file.
    sheet             Sheet containing the desired data range.
    num_rows          Length of the data range.
    num_cols          Width of the data range.
    rows_to_skip      Nr. of rows to skip before the data range.

    PORT: the original called read_excel with usecols=range(num_cols + 1), which
    pandas >= 2 rejects when the sheet has fewer columns (out-of-bounds). The
    whole sheet is read and sliced instead; the result is the same array
    (column A dropped as index, rows/columns clipped to the used range).
    """
    df = pd.read_excel(source_file, sheet_name=sheet, header=None)
    block = df.iloc[rows_to_skip:rows_to_skip + num_rows, 1:num_cols + 1]
    # Columns that also hold text elsewhere in the sheet (e.g. "Split" in B2) are
    # read as object by pandas, even when the requested cells are numeric: convert
    # cell by cell, and keep the raw object array only if real text is requested.
    try:
        var = block.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError):
        return block.to_numpy()
    return np.nan_to_num(var, nan=-1)


def write_output(output_file, sheet_name, array, idx, cols, rows_to_skip=0,
                 float_format="%.4f"):
    """Write a numpy array (with index and column titles) into an Excel sheet.

    If the file already exists, the sheet is written into it without touching
    the other sheets; cells are overlaid on the existing sheet, if any.

    Parameters:
    output_file       Destination Excel file.
    sheet_name        Destination sheet.
    array             Numpy array.
    idx               Index of the output dataframe.
    cols              Column titles of the output dataframe.
    rows_to_skip      Nr. of rows to skip before the dataframe.
    float_format      Format string for floating point numbers.

    PORT: the original assigned writer.book / writer.sheets and called
    writer.save(), all removed in pandas >= 2. ExcelWriter in append mode
    ("a" + if_sheet_exists="overlay") does the same job.
    """
    data_df = pd.DataFrame(data=array, index=idx, columns=cols)
    exists = Path(output_file).exists()
    kwargs = dict(mode="a", if_sheet_exists="overlay") if exists else dict(mode="w")
    with pd.ExcelWriter(output_file, engine="openpyxl", **kwargs) as writer:
        data_df.to_excel(writer, sheet_name=sheet_name, startrow=rows_to_skip,
                         float_format=float_format)
