"""Spectral operators shared by design solvers."""


def _cholesky_logdet(L):
    return 2 * L.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
