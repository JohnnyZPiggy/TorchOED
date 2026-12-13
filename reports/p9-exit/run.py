"""Evaluate the six frozen continuum references in P9 gates §231 and §235."""

import torch

from torchoed import expdecay_efficiency_certificate, mm_efficiency_certificate

MM = (
    ([.402699747849277, 1], [.5, .5], 1., 10., .977990429626227),
    ([.137048884039105, .256883876759608, 1],
     [.294847597227871, .214309047245979, .490843355526151], .1, 1., .839248108154533),
    ([.097841766391153, .462728477573223, 1],
     [.235221153036610, .320661131768562, .444117715194828], .1, 10., .794550302225656),
)
EXPDECAY = (
    ([0., .232088419035683, 1.],
     [.457570413423764, .345080002267135, .197349584309102], 1., 5., .787540590680549),
    ([0., .063623959622229, .273828504514910, .899756997948185],
     [.420109062238902, .301914206350974, .148465674098937, .129511057311187], 1., 20., .690911796668888),
    ([0., .254034126020173, 1.],
     [.447540980068453, .329455343898600, .223003676032947], .5, 4., .778658996106870),
)


def main():
    print("| Model | Interval | Leaves | Lower | Upper | Reference | Verdict |")
    print("|---|---|---:|---:|---:|---:|---|")
    count = 0
    for name, certificate, fixtures in (
        ("Michaelis–Menten", mm_efficiency_certificate, MM),
        ("Exponential decay", expdecay_efficiency_certificate, EXPDECAY),
    ):
        for x, w, lo, hi, reference in fixtures:
            a, b = (torch.tensor(v, dtype=torch.float64) for v in (x, w))
            result = certificate(a, b, lo, hi, tol=1e-6, coordinate="log")
            lower, upper = result["lower"], result["upper"]
            match = lower >= reference - 1e-6 and reference <= upper + 1e-12
            count += match
            verdict = "MATCH" if match else "NO MATCH"
            print(f"| {name} | [{lo:g}, {hi:g}] | {result['leaves']} | {lower:.15f} | "
                  f"{upper:.15f} | {reference:.15f} | {verdict} |")
    print(f"\nP9 exit claim: published/closed-form minimax references certified ({count}/6).")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
