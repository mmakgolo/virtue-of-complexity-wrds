"""Run the exact-checkpoint capture, then render the requested preliminary report."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    stage = Path(__file__).resolve().parent
    root = stage.parents[1]
    capture = root / 'kmz_capture.py'
    builder = stage / 'build_report.py'
    pdf_python = Path(os.environ['KMZ_PDF_PYTHON'])
    for needed in (capture, builder, pdf_python):
        if not needed.is_file():
            raise FileNotFoundError(needed)
    snapshot = stage / 'snapshot_6000.ipynb'
    pdf = root / 'Preliminary WRDS Validation - 6000 Draws.pdf'
    subprocess.run([sys.executable, '-B', '-X', 'utf8', '-u', str(capture)], cwd=root, check=True)
    subprocess.run([str(pdf_python), '-B', '-X', 'utf8', str(builder), '--notebook', str(snapshot),
                    '--expected-draws', '6000', '--output', str(pdf)], cwd=root, check=True)
    print(f'Preliminary report published: {pdf}', flush=True)


if __name__ == '__main__':
    main()
