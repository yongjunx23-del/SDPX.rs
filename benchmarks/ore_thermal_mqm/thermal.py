"""Ungauged internal energy of two massive commutator-coupled bosonic matrices."""

import matrix_model


def build(args):
    return matrix_model.build(args, thermal=True)
