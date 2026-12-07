\name{torchoed}
\alias{toe_generate}
\alias{toe_evaluate}
\alias{toe_compare}
\alias{toe_fit}
\alias{toe_profile}
\alias{toe_studio}
\title{TorchOED Design Tools for R}
\description{Thin wrappers for the Python TorchOED tools in the user's Python environment.}
\usage{
toe_generate(levels, model, n, criterion = "D", seed = 0L)
toe_evaluate(runs, model)
toe_compare(levels, model, designs, criterion = "D", seed = 0L)
toe_fit(runs, y, model)
toe_profile(runs, y, model, factor, at, grid)
toe_studio(endpoint, body)
}
\arguments{
\item{levels}{Integer vector of factor level counts.}
\item{model}{Model name, linear or quadratic.}
\item{n}{Number of runs.}
\item{criterion}{Design criterion, D, A or I.}
\item{seed}{Integer random seed.}
\item{runs}{Numeric matrix or data frame of coded design rows.}
\item{designs}{List of run counts or Python candidate ID vectors.}
\item{y}{Numeric response vector.}
\item{factor}{Factor index, using Python's zero-based indexing.}
\item{at}{Numeric vector of fixed factor values.}
\item{grid}{Numeric vector of factor values to profile.}
\item{endpoint}{Studio API endpoint name: generate, evaluate, compare, export, import, fit, or profile.}
\item{body}{Named list matching the Studio HTTP API JSON request body.}
}
\value{Generate returns a data frame with columns x1 to xk, one-based integer ids
and numeric scalar certificate attributes. Profile returns a data frame with x
and prediction fields, retaining interval matrices as columns. Studio returns a
named list matching the Studio HTTP API JSON response. Other tools return named
lists matching the Python results.}
