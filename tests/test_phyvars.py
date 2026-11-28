from itertools import chain

from stagpy import phyvars


def test_dim() -> None:
    allvars = chain(
        phyvars.FIELD.variables.values(), phyvars.RPROF.values(), phyvars.TIME.values()
    )
    for var in allvars:
        if var.dim != "1":
            assert var.dim in phyvars.SCALES
