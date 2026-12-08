import sys
import pathlib

sys.path.append(pathlib.Path(f'{__file__}/../modules').parent.resolve())

# Fooocus parses the command line on import (args_manager); hide unittest's own arguments from it.
sys.argv = sys.argv[:1]
